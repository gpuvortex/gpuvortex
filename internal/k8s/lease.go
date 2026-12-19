// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package k8s

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"strings"
	"sync"
	"time"

	coordinationv1 "k8s.io/api/coordination/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

const (
	// DefaultNamespaceClaimLeaseName is the coordination.k8s.io/v1 Lease object name inside pooled namespaces.
	DefaultNamespaceClaimLeaseName = "gpuvortex-namespace-claim"
	// DefaultLeaseDurationSeconds is the default duration of a pooled namespace Lease claim.
	DefaultLeaseDurationSeconds int32 = 300
	// DefaultPoolNamespacePrefix is the default prefix for pooled workload namespaces.
	DefaultPoolNamespacePrefix = "gpuvortex-run-pool-"

	// NamespaceClaimStateLocked indicates a namespace slot is locked during provisioning.
	NamespaceClaimStateLocked = "locked"
	// NamespaceClaimStateOccupied indicates a namespace slot is actively occupied by a deployment.
	NamespaceClaimStateOccupied = "occupied"
	// NamespaceClaimStateReleased indicates a namespace slot has been cleanly released for reuse.
	NamespaceClaimStateReleased = "released"

	// LabelNamespacePool marks Kubernetes namespaces managed as part of the reusable pool.
	LabelNamespacePool = "gpuvortex.ai/namespace-pool"
	// LabelPoolClusterID records the sanitized owning cluster ID label on pooled namespaces and Leases.
	LabelPoolClusterID = "gpuvortex.ai/cluster-id"
	// AnnotationClaimClusterID records the exact owning cluster ID on pooled namespaces and Leases.
	AnnotationClaimClusterID = "gpuvortex.ai/cluster-id"
	// AnnotationClaimDeploymentID records the owning deployment ID on pooled namespace Leases.
	AnnotationClaimDeploymentID = "gpuvortex.ai/deployment-id"
	// AnnotationClaimInstanceID records the owning control-plane instance ID on pooled namespace Leases.
	AnnotationClaimInstanceID = "gpuvortex.ai/instance-id"
	// AnnotationClaimState records the lifecycle state of a pooled namespace Lease.
	AnnotationClaimState = "gpuvortex.ai/claim-state"

	maxPoolSlots = 64
)

// NamespaceClaim describes an active or released coordination.k8s.io/v1 Lease claim on a pooled namespace.
type NamespaceClaim struct {
	Namespace            string    `json:"namespace"`
	LeaseName            string    `json:"leaseName"`
	HolderIdentity       string    `json:"holderIdentity"`
	ClusterID            string    `json:"clusterId"`
	DeploymentID         string    `json:"deploymentId"`
	State                string    `json:"state"`
	LeaseDurationSeconds int32     `json:"leaseDurationSeconds"`
	RenewedAt            time.Time `json:"renewedAt"`
	ResourceVersion      string    `json:"resourceVersion,omitempty"`
}

// ManagedNamespace summarizes a GPUVortex-managed dynamic or pooled namespace observed in Kubernetes.
type ManagedNamespace struct {
	Name              string          `json:"name"`
	PoolManaged       bool            `json:"poolManaged"`
	Phase             string          `json:"phase"`
	ActiveDeployments []string        `json:"activeDeployments"`
	ActiveLease       *NamespaceClaim `json:"activeLease,omitempty"`
	LeaseExpired      bool            `json:"leaseExpired"`
	Protected         bool            `json:"protected"`
}

// MonitoringComponentStatus captures live cluster discovery state for an observability stack component.
type MonitoringComponentStatus struct {
	Name        string `json:"name"`
	Detected    bool   `json:"detected"`
	Status      string `json:"status"`
	Namespace   string `json:"namespace,omitempty"`
	ServiceName string `json:"serviceName,omitempty"`
	Endpoint    string `json:"endpoint,omitempty"`
	Detail      string `json:"detail,omitempty"`
}

// FormatHolderIdentity builds the canonical Lease holderIdentity string.
func FormatHolderIdentity(instanceID, clusterID, deploymentID string) string {
	inst := strings.TrimSpace(instanceID)
	if inst == "" {
		inst = "gpuvortex-local"
	}
	return inst + ":" + strings.TrimSpace(clusterID) + ":" + strings.TrimSpace(deploymentID)
}

// ParseHolderIdentity extracts instanceID, clusterID, and deploymentID from a canonical holderIdentity string.
func ParseHolderIdentity(holder string) (instanceID, clusterID, deploymentID string, ok bool) {
	parts := strings.SplitN(strings.TrimSpace(holder), ":", 3)
	if len(parts) != 3 {
		return "", "", "", false
	}
	if parts[0] == "" || parts[1] == "" || parts[2] == "" {
		return "", "", "", false
	}
	return parts[0], parts[1], parts[2], true
}

// IsProtectedNamespace reports whether namespace must never be mutated, leased, or deleted as a workload namespace.
func IsProtectedNamespace(namespace, storageNamespace string) bool {
	ns := strings.TrimSpace(namespace)
	if ns == "" {
		return true
	}
	if _, protected := protectedNamespaces[ns]; protected {
		return true
	}
	if ns == dynamoSystemNS {
		return true
	}
	if sn := strings.TrimSpace(storageNamespace); sn != "" && ns == sn {
		return true
	}
	return false
}

func isLeaseExpired(renewTime time.Time, durationSeconds int32, now time.Time) bool {
	if durationSeconds <= 0 || renewTime.IsZero() {
		return true
	}
	return now.After(renewTime.Add(time.Duration(durationSeconds) * time.Second))
}

func claimFromLease(lease *coordinationv1.Lease, now time.Time) (NamespaceClaim, bool) {
	if lease == nil {
		return NamespaceClaim{}, true
	}
	var holder string
	if lease.Spec.HolderIdentity != nil {
		holder = strings.TrimSpace(*lease.Spec.HolderIdentity)
	}
	duration := DefaultLeaseDurationSeconds
	if lease.Spec.LeaseDurationSeconds != nil {
		duration = *lease.Spec.LeaseDurationSeconds
	}
	var renewedAt time.Time
	if lease.Spec.RenewTime != nil && !lease.Spec.RenewTime.IsZero() {
		renewedAt = lease.Spec.RenewTime.Time.UTC()
	} else if lease.Spec.AcquireTime != nil && !lease.Spec.AcquireTime.IsZero() {
		renewedAt = lease.Spec.AcquireTime.Time.UTC()
	}

	clusterID := strings.TrimSpace(lease.Annotations[AnnotationClaimClusterID])
	deploymentID := strings.TrimSpace(lease.Annotations[AnnotationClaimDeploymentID])
	state := strings.ToLower(strings.TrimSpace(lease.Annotations[AnnotationClaimState]))
	if _, parsedCluster, parsedDep, ok := ParseHolderIdentity(holder); ok {
		if clusterID == "" {
			clusterID = parsedCluster
		}
		if deploymentID == "" {
			deploymentID = parsedDep
		}
	}
	if clusterID == "" {
		clusterID = strings.TrimSpace(lease.Labels[LabelPoolClusterID])
	}
	if state == "" {
		if holder == "" {
			state = NamespaceClaimStateReleased
		} else {
			state = NamespaceClaimStateOccupied
		}
	}

	claim := NamespaceClaim{
		Namespace:            lease.Namespace,
		LeaseName:            lease.Name,
		HolderIdentity:       holder,
		ClusterID:            clusterID,
		DeploymentID:         deploymentID,
		State:                state,
		LeaseDurationSeconds: duration,
		RenewedAt:            renewedAt,
		ResourceVersion:      lease.ResourceVersion,
	}
	expired := isLeaseExpired(renewedAt, duration, now)
	return claim, expired
}

func (c *KubeClient) effectivePoolPrefix(override string) string {
	if p := strings.TrimSpace(override); p != "" {
		return p
	}
	c.mu.RLock()
	p := c.poolNamespacePrefix
	c.mu.RUnlock()
	if strings.TrimSpace(p) != "" {
		return strings.TrimSpace(p)
	}
	return DefaultPoolNamespacePrefix
}

func (c *KubeClient) lockPoolCluster(clusterKey string) func() {
	key := strings.TrimSpace(clusterKey)
	if key == "" {
		key = "_default"
	}
	c.poolLocksMu.Lock()
	if c.poolLocks == nil {
		c.poolLocks = make(map[string]*sync.Mutex)
	}
	mu, ok := c.poolLocks[key]
	if !ok {
		mu = &sync.Mutex{}
		c.poolLocks[key] = mu
	}
	c.poolLocksMu.Unlock()
	mu.Lock()
	return mu.Unlock
}

func namespaceOwnedByOtherCluster(ns *corev1.Namespace, clusterID string) bool {
	if ns == nil {
		return false
	}
	if owner := strings.TrimSpace(ns.Annotations[AnnotationClaimClusterID]); owner != "" && owner != clusterID {
		return true
	}
	if ownerLabel := strings.TrimSpace(ns.Labels[LabelPoolClusterID]); ownerLabel != "" && ownerLabel != sanitizeLabelValue(clusterID) {
		return true
	}
	return false
}

func (c *KubeClient) AcquirePoolNamespace(ctx context.Context, kubeconfig, poolPrefix, clusterID, deploymentID, instanceID string) (NamespaceClaim, error) {
	cid := strings.TrimSpace(clusterID)
	depID := strings.TrimSpace(deploymentID)
	if cid == "" {
		return NamespaceClaim{}, errors.New("clusterID is required to acquire pool namespace")
	}
	if depID == "" {
		return NamespaceClaim{}, errors.New("deploymentID is required to acquire pool namespace")
	}
	instID := strings.TrimSpace(instanceID)
	if instID == "" {
		instID = "gpuvortex-local"
	}
	prefix := c.effectivePoolPrefix(poolPrefix)
	if IsProtectedNamespace(prefix+"01", c.storageNamespace) {
		return NamespaceClaim{}, fmt.Errorf("pool namespace prefix %q targets a protected namespace", prefix)
	}

	unlock := c.lockPoolCluster(cid)
	defer unlock()

	bundle, err := c.clientsFor(kubeconfig)
	if err != nil {
		return NamespaceClaim{}, err
	}

	existingNS := make(map[string]corev1.Namespace)
	if nsList, listErr := bundle.Typed.CoreV1().Namespaces().List(ctx, metav1.ListOptions{}); listErr == nil {
		for _, ns := range nsList.Items {
			existingNS[ns.Name] = ns
		}
	} else if !IsForbiddenError(listErr) && !apierrors.IsNotFound(listErr) {
		return NamespaceClaim{}, wrapKubeError("list namespaces for pool acquisition", listErr)
	}

	holder := FormatHolderIdentity(instID, cid, depID)
	duration := DefaultLeaseDurationSeconds
	sanitizedCluster := sanitizeLabelValue(cid)

	for slot := 1; slot <= maxPoolSlots; slot++ {
		nsName := fmt.Sprintf("%s%02d", prefix, slot)
		if IsProtectedNamespace(nsName, c.storageNamespace) {
			continue
		}

		nsObj, found := existingNS[nsName]
		if !found {
			fetched, getErr := bundle.Typed.CoreV1().Namespaces().Get(ctx, nsName, metav1.GetOptions{})
			if getErr == nil {
				nsObj = *fetched
				found = true
			} else if !apierrors.IsNotFound(getErr) {
				return NamespaceClaim{}, wrapKubeError("get pool namespace "+nsName, getErr)
			}
		}

		if found {
			if nsObj.Status.Phase == corev1.NamespaceTerminating || nsObj.DeletionTimestamp != nil {
				continue
			}
			if namespaceOwnedByOtherCluster(&nsObj, cid) {
				continue
			}
		} else {
			createNS := &corev1.Namespace{
				ObjectMeta: metav1.ObjectMeta{
					Name: nsName,
					Labels: map[string]string{
						managedByLabelKey:     managedByLabelValue,
						"gpuvortex.ai/domain": "inference",
						LabelNamespacePool:    "true",
						LabelPoolClusterID:    sanitizedCluster,
					},
					Annotations: map[string]string{
						AnnotationClaimClusterID: cid,
					},
				},
			}
			created, createErr := bundle.Typed.CoreV1().Namespaces().Create(ctx, createNS, metav1.CreateOptions{})
			if createErr != nil {
				if apierrors.IsAlreadyExists(createErr) {
					fetched, getErr := bundle.Typed.CoreV1().Namespaces().Get(ctx, nsName, metav1.GetOptions{})
					if getErr != nil {
						return NamespaceClaim{}, wrapKubeError("re-read existing pool namespace "+nsName, getErr)
					}
					if fetched.Status.Phase == corev1.NamespaceTerminating || fetched.DeletionTimestamp != nil {
						continue
					}
					if namespaceOwnedByOtherCluster(fetched, cid) {
						continue
					}
				} else {
					return NamespaceClaim{}, wrapKubeError("create pool namespace "+nsName, createErr)
				}
			} else if created != nil {
				existingNS[nsName] = *created
			}
		}

		// Never claim a namespace that still holds active DynamoGraphDeployment CRs.
		crList, listCRErr := bundle.Dynamic.Resource(DynamoGraphDeploymentGVR).Namespace(nsName).List(ctx, metav1.ListOptions{})
		if listCRErr != nil && !apierrors.IsNotFound(listCRErr) {
			return NamespaceClaim{}, wrapKubeError("list DynamoGraphDeployments in pool namespace "+nsName, listCRErr)
		}
		if crList != nil && len(crList.Items) > 0 {
			continue
		}

		now := time.Now().UTC()
		nowMicro := metav1.NewMicroTime(now)
		leaseClient := bundle.Typed.CoordinationV1().Leases(nsName)
		existingLease, getLeaseErr := leaseClient.Get(ctx, DefaultNamespaceClaimLeaseName, metav1.GetOptions{})
		if apierrors.IsNotFound(getLeaseErr) {
			var transitions int32
			newLease := &coordinationv1.Lease{
				ObjectMeta: metav1.ObjectMeta{
					Name:      DefaultNamespaceClaimLeaseName,
					Namespace: nsName,
					Labels: map[string]string{
						managedByLabelKey:  managedByLabelValue,
						LabelNamespacePool: "true",
						LabelPoolClusterID: sanitizedCluster,
					},
					Annotations: map[string]string{
						AnnotationClaimClusterID:    cid,
						AnnotationClaimDeploymentID: depID,
						AnnotationClaimInstanceID:   instID,
						AnnotationClaimState:        NamespaceClaimStateOccupied,
					},
				},
				Spec: coordinationv1.LeaseSpec{
					HolderIdentity:       &holder,
					LeaseDurationSeconds: &duration,
					AcquireTime:          &nowMicro,
					RenewTime:            &nowMicro,
					LeaseTransitions:     &transitions,
				},
			}
			createdLease, createLeaseErr := leaseClient.Create(ctx, newLease, metav1.CreateOptions{})
			if createLeaseErr != nil {
				if apierrors.IsConflict(createLeaseErr) || apierrors.IsAlreadyExists(createLeaseErr) {
					continue
				}
				return NamespaceClaim{}, wrapKubeError("create namespace lease "+nsName+"/"+DefaultNamespaceClaimLeaseName, createLeaseErr)
			}
			claim, _ := claimFromLease(createdLease, now)
			if claim.Namespace == "" {
				claim.Namespace = nsName
			}
			if claim.LeaseName == "" {
				claim.LeaseName = DefaultNamespaceClaimLeaseName
			}
			return claim, nil
		}
		if getLeaseErr != nil {
			return NamespaceClaim{}, wrapKubeError("get namespace lease "+nsName+"/"+DefaultNamespaceClaimLeaseName, getLeaseErr)
		}

		existingClaim, expired := claimFromLease(existingLease, now)
		if existingClaim.ClusterID != "" && existingClaim.ClusterID != cid {
			continue
		}
		if existingClaim.State != NamespaceClaimStateReleased && existingClaim.HolderIdentity != "" && !expired {
			continue
		}

		updatedLease := existingLease.DeepCopy()
		if updatedLease.Labels == nil {
			updatedLease.Labels = make(map[string]string)
		}
		updatedLease.Labels[managedByLabelKey] = managedByLabelValue
		updatedLease.Labels[LabelNamespacePool] = "true"
		updatedLease.Labels[LabelPoolClusterID] = sanitizedCluster
		if updatedLease.Annotations == nil {
			updatedLease.Annotations = make(map[string]string)
		}
		updatedLease.Annotations[AnnotationClaimClusterID] = cid
		updatedLease.Annotations[AnnotationClaimDeploymentID] = depID
		updatedLease.Annotations[AnnotationClaimInstanceID] = instID
		updatedLease.Annotations[AnnotationClaimState] = NamespaceClaimStateOccupied

		var nextTransitions int32 = 1
		if updatedLease.Spec.LeaseTransitions != nil {
			nextTransitions = *updatedLease.Spec.LeaseTransitions + 1
		}
		updatedLease.Spec.HolderIdentity = &holder
		updatedLease.Spec.LeaseDurationSeconds = &duration
		updatedLease.Spec.AcquireTime = &nowMicro
		updatedLease.Spec.RenewTime = &nowMicro
		updatedLease.Spec.LeaseTransitions = &nextTransitions

		savedLease, updateErr := leaseClient.Update(ctx, updatedLease, metav1.UpdateOptions{})
		if updateErr != nil {
			if apierrors.IsConflict(updateErr) {
				continue
			}
			return NamespaceClaim{}, wrapKubeError("update namespace lease "+nsName+"/"+DefaultNamespaceClaimLeaseName, updateErr)
		}
		claim, _ := claimFromLease(savedLease, now)
		return claim, nil
	}

	return NamespaceClaim{}, fmt.Errorf("no available pool namespaces under prefix %q (checked %d slots)", prefix, maxPoolSlots)
}

func (c *KubeClient) ReleasePoolNamespace(ctx context.Context, kubeconfig string, claim NamespaceClaim) error {
	nsName := strings.TrimSpace(claim.Namespace)
	if nsName == "" {
		return errors.New("pool namespace is required to release lease")
	}
	if IsProtectedNamespace(nsName, c.storageNamespace) {
		return fmt.Errorf("refusing to release protected namespace %q", nsName)
	}
	expectedHolder := strings.TrimSpace(claim.HolderIdentity)
	if expectedHolder == "" {
		return errors.New("holderIdentity is required to verify lease ownership")
	}
	leaseName := strings.TrimSpace(claim.LeaseName)
	if leaseName == "" {
		leaseName = DefaultNamespaceClaimLeaseName
	}

	unlock := c.lockPoolCluster(claim.ClusterID)
	defer unlock()

	bundle, err := c.clientsFor(kubeconfig)
	if err != nil {
		return err
	}

	leaseClient := bundle.Typed.CoordinationV1().Leases(nsName)
	lease, err := leaseClient.Get(ctx, leaseName, metav1.GetOptions{})
	if err != nil {
		return wrapKubeError("verify namespace lease ownership "+nsName+"/"+leaseName, err)
	}

	now := time.Now().UTC()
	current, expired := claimFromLease(lease, now)
	if current.State == NamespaceClaimStateReleased || current.HolderIdentity == "" {
		return fmt.Errorf("cannot release pool namespace %q: lease is already released or unowned", nsName)
	}
	if current.HolderIdentity != expectedHolder {
		return fmt.Errorf("cannot release pool namespace %q: lease holder mismatch (held by %q, expected %q)", nsName, current.HolderIdentity, expectedHolder)
	}
	if claim.ClusterID != "" && current.ClusterID != "" && current.ClusterID != claim.ClusterID {
		return fmt.Errorf("cannot release pool namespace %q: cluster ownership mismatch (owned by %q, caller %q)", nsName, current.ClusterID, claim.ClusterID)
	}
	if expired {
		return fmt.Errorf("cannot release pool namespace %q: lease has expired and ownership is no longer valid", nsName)
	}

	crList, err := bundle.Dynamic.Resource(DynamoGraphDeploymentGVR).Namespace(nsName).List(ctx, metav1.ListOptions{})
	if err != nil {
		return wrapKubeError("verify pool namespace "+nsName+" is empty before release", err)
	}
	if crList != nil && len(crList.Items) > 0 {
		return fmt.Errorf("cannot release pool namespace %q: %d active DynamoGraphDeployment resource(s) still exist", nsName, len(crList.Items))
	}

	updated := lease.DeepCopy()
	if updated.Annotations == nil {
		updated.Annotations = make(map[string]string)
	}
	updated.Annotations[AnnotationClaimState] = NamespaceClaimStateReleased
	updated.Annotations[AnnotationClaimDeploymentID] = ""
	updated.Annotations[AnnotationClaimInstanceID] = ""
	if updated.Annotations[AnnotationClaimClusterID] == "" && current.ClusterID != "" {
		updated.Annotations[AnnotationClaimClusterID] = current.ClusterID
	}
	nowMicro := metav1.NewMicroTime(now)
	updated.Spec.HolderIdentity = nil
	updated.Spec.RenewTime = &nowMicro

	if _, err := leaseClient.Update(ctx, updated, metav1.UpdateOptions{}); err != nil {
		return wrapKubeError("release namespace lease "+nsName+"/"+leaseName, err)
	}
	return nil
}

func (c *KubeClient) ListManagedNamespaces(ctx context.Context, kubeconfig, dynamicPrefix, poolPrefix string) ([]ManagedNamespace, error) {
	dynPrefix := strings.TrimSpace(dynamicPrefix)
	if dynPrefix == "" {
		dynPrefix = c.namespacePrefix
	}
	pPrefix := c.effectivePoolPrefix(poolPrefix)

	bundle, err := c.clientsFor(kubeconfig)
	if err != nil {
		return nil, err
	}

	nsList, err := bundle.Typed.CoreV1().Namespaces().List(ctx, metav1.ListOptions{})
	if err != nil {
		return nil, wrapKubeError("list namespaces", err)
	}

	now := time.Now().UTC()
	out := make([]ManagedNamespace, 0)
	for _, ns := range nsList.Items {
		isDynamic := dynPrefix != "" && strings.HasPrefix(ns.Name, dynPrefix)
		isPool := (pPrefix != "" && strings.HasPrefix(ns.Name, pPrefix)) || ns.Labels[LabelNamespacePool] == "true"
		isLabeledWorkload := ns.Labels[managedByLabelKey] == managedByLabelValue && ns.Labels["gpuvortex.ai/domain"] == "inference"
		if !isDynamic && !isPool && !isLabeledWorkload {
			continue
		}

		phase := string(ns.Status.Phase)
		if phase == "" {
			phase = string(corev1.NamespaceActive)
		}

		activeDeps := []string{}
		if crList, crErr := bundle.Dynamic.Resource(DynamoGraphDeploymentGVR).Namespace(ns.Name).List(ctx, metav1.ListOptions{}); crErr == nil && crList != nil {
			names := make([]string, 0, len(crList.Items))
			for _, item := range crList.Items {
				if n := strings.TrimSpace(item.GetName()); n != "" {
					names = append(names, n)
				}
			}
			activeDeps = uniqueSortedStrings(names)
		}

		var activeLease *NamespaceClaim
		leaseExpired := false
		if lease, leaseErr := bundle.Typed.CoordinationV1().Leases(ns.Name).Get(ctx, DefaultNamespaceClaimLeaseName, metav1.GetOptions{}); leaseErr == nil && lease != nil {
			claim, expired := claimFromLease(lease, now)
			if claim.State != NamespaceClaimStateReleased && claim.HolderIdentity != "" {
				cp := claim
				activeLease = &cp
				leaseExpired = expired
			}
		}

		out = append(out, ManagedNamespace{
			Name:              ns.Name,
			PoolManaged:       isPool,
			Phase:             phase,
			ActiveDeployments: activeDeps,
			ActiveLease:       activeLease,
			LeaseExpired:      leaseExpired,
			Protected:         IsProtectedNamespace(ns.Name, c.storageNamespace),
		})
	}

	sort.Slice(out, func(i, j int) bool {
		return out[i].Name < out[j].Name
	})
	return out, nil
}
