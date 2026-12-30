// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package store

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	_ "modernc.org/sqlite"
)

// sqlitePlanTimeLayout formats UTC timestamps with fixed 9-digit fractional seconds
// (valid RFC3339Nano) so SQLite lexicographic ORDER BY created_at DESC matches chronological order.
const sqlitePlanTimeLayout = "2006-01-02T15:04:05.000000000Z"

// SQLiteStore implements Store using pure-Go modernc.org/sqlite (CGO_ENABLED=0).
type SQLiteStore struct {
	db *sql.DB
}

type columnAddition struct {
	table  string
	column string
	stmt   string
}

type migration struct {
	version int
	stmts   []string
	columns []columnAddition
}

var sqliteMigrations = []migration{
	{
		version: 1,
		stmts: []string{
			`CREATE TABLE IF NOT EXISTS clusters (
				id TEXT PRIMARY KEY,
				name TEXT NOT NULL,
				description TEXT NOT NULL DEFAULT '',
				kubeconfig_set INTEGER NOT NULL DEFAULT 0,
				kubeconfig TEXT NOT NULL DEFAULT '',
				ready INTEGER NOT NULL DEFAULT 0,
				k8s_version TEXT NOT NULL DEFAULT '',
				gpus_json TEXT NOT NULL DEFAULT '[]',
				created_at TEXT NOT NULL
			);`,
			`CREATE TABLE IF NOT EXISTS deployments (
				id TEXT PRIMARY KEY,
				name TEXT NOT NULL,
				cluster_id TEXT NOT NULL,
				namespace TEXT NOT NULL,
				model TEXT NOT NULL,
				preset TEXT NOT NULL,
				engine TEXT NOT NULL,
				replicas INTEGER NOT NULL,
				tensor_parallel_size INTEGER NOT NULL,
				status TEXT NOT NULL,
				endpoint_url TEXT NOT NULL,
				manifest TEXT NOT NULL,
				created_at TEXT NOT NULL
			);`,
			`CREATE INDEX IF NOT EXISTS idx_deployments_cluster ON deployments(cluster_id);`,
			`CREATE TABLE IF NOT EXISTS volumes (
				id TEXT PRIMARY KEY,
				cluster_id TEXT NOT NULL,
				name TEXT NOT NULL,
				kind TEXT NOT NULL,
				namespace TEXT NOT NULL,
				capacity TEXT NOT NULL,
				path TEXT NOT NULL DEFAULT '',
				created_at TEXT NOT NULL
			);`,
			`CREATE INDEX IF NOT EXISTS idx_volumes_cluster ON volumes(cluster_id);`,
			`CREATE TABLE IF NOT EXISTS model_cache (
				id TEXT PRIMARY KEY,
				cluster_id TEXT NOT NULL,
				volume_id TEXT NOT NULL DEFAULT '',
				repo_id TEXT NOT NULL,
				revision TEXT NOT NULL,
				status TEXT NOT NULL,
				created_at TEXT NOT NULL
			);`,
			`CREATE INDEX IF NOT EXISTS idx_model_cache_cluster ON model_cache(cluster_id);`,
		},
	},
	{
		version: 2,
		columns: []columnAddition{
			{
				table:  "clusters",
				column: "node_summary_json",
				stmt:   `ALTER TABLE clusters ADD COLUMN node_summary_json TEXT NOT NULL DEFAULT '{}';`,
			},
			{
				table:  "clusters",
				column: "inventory_level",
				stmt:   `ALTER TABLE clusters ADD COLUMN inventory_level TEXT NOT NULL DEFAULT 'verified';`,
			},
			{
				table:  "clusters",
				column: "warnings_json",
				stmt:   `ALTER TABLE clusters ADD COLUMN warnings_json TEXT NOT NULL DEFAULT '[]';`,
			},
		},
	},
	{
		version: 3,
		columns: []columnAddition{
			{
				table:  "deployments",
				column: "roles_json",
				stmt:   `ALTER TABLE deployments ADD COLUMN roles_json TEXT NOT NULL DEFAULT '{}';`,
			},
			{
				table:  "deployments",
				column: "autoscaling_json",
				stmt:   `ALTER TABLE deployments ADD COLUMN autoscaling_json TEXT NOT NULL DEFAULT '{}';`,
			},
			{
				table:  "deployments",
				column: "plan_id",
				stmt:   `ALTER TABLE deployments ADD COLUMN plan_id TEXT NOT NULL DEFAULT '';`,
			},
			{
				table:  "deployments",
				column: "volume_id",
				stmt:   `ALTER TABLE deployments ADD COLUMN volume_id TEXT NOT NULL DEFAULT '';`,
			},
		},
		stmts: []string{
			`CREATE TABLE IF NOT EXISTS deployment_plans (
				id TEXT PRIMARY KEY,
				cluster_id TEXT NOT NULL,
				digest TEXT NOT NULL,
				request_json TEXT NOT NULL,
				manifest TEXT NOT NULL,
				preflight_json TEXT NOT NULL,
				capacity_json TEXT NOT NULL,
				created_at TEXT NOT NULL,
				expires_at TEXT NOT NULL
			);`,
			`CREATE INDEX IF NOT EXISTS idx_deployment_plans_cluster ON deployment_plans(cluster_id);`,
		},
	},
	{
		version: 4,
		stmts: []string{
			`CREATE TABLE IF NOT EXISTS volumes (
				id TEXT PRIMARY KEY,
				cluster_id TEXT NOT NULL,
				name TEXT NOT NULL,
				kind TEXT NOT NULL,
				namespace TEXT NOT NULL,
				capacity TEXT NOT NULL,
				path TEXT NOT NULL DEFAULT '',
				created_at TEXT NOT NULL
			);`,
			`CREATE INDEX IF NOT EXISTS idx_volumes_cluster ON volumes(cluster_id);`,
			`CREATE TABLE IF NOT EXISTS model_cache (
				id TEXT PRIMARY KEY,
				cluster_id TEXT NOT NULL,
				volume_id TEXT NOT NULL DEFAULT '',
				repo_id TEXT NOT NULL,
				revision TEXT NOT NULL,
				status TEXT NOT NULL,
				created_at TEXT NOT NULL
			);`,
			`CREATE INDEX IF NOT EXISTS idx_model_cache_cluster ON model_cache(cluster_id);`,
		},
		columns: []columnAddition{
			{
				table:  "model_cache",
				column: "job_name",
				stmt:   `ALTER TABLE model_cache ADD COLUMN job_name TEXT NOT NULL DEFAULT '';`,
			},
			{
				table:  "model_cache",
				column: "size_bytes",
				stmt:   `ALTER TABLE model_cache ADD COLUMN size_bytes INTEGER NOT NULL DEFAULT 0;`,
			},
			{
				table:  "model_cache",
				column: "failure_detail",
				stmt:   `ALTER TABLE model_cache ADD COLUMN failure_detail TEXT NOT NULL DEFAULT '';`,
			},
			{
				table:  "model_cache",
				column: "scanned_nodes_json",
				stmt:   `ALTER TABLE model_cache ADD COLUMN scanned_nodes_json TEXT NOT NULL DEFAULT '[]';`,
			},
			{
				table:  "model_cache",
				column: "updated_at",
				stmt:   `ALTER TABLE model_cache ADD COLUMN updated_at TEXT NOT NULL DEFAULT '';`,
			},
			{
				table:  "volumes",
				column: "last_scan_at",
				stmt:   `ALTER TABLE volumes ADD COLUMN last_scan_at TEXT NOT NULL DEFAULT '';`,
			},
			{
				table:  "volumes",
				column: "status",
				stmt:   `ALTER TABLE volumes ADD COLUMN status TEXT NOT NULL DEFAULT 'ready';`,
			},
		},
	},
	{
		version: 5,
		stmts: []string{
			`CREATE TABLE IF NOT EXISTS estimate_runs (
				id TEXT PRIMARY KEY,
				kind TEXT NOT NULL,
				cluster_id TEXT NOT NULL DEFAULT '',
				model TEXT NOT NULL,
				request_json TEXT NOT NULL,
				result_json TEXT NOT NULL DEFAULT '{}',
				status TEXT NOT NULL,
				runtime_profile TEXT NOT NULL,
				engine_version TEXT NOT NULL DEFAULT '',
				error_detail TEXT NOT NULL DEFAULT '',
				created_at TEXT NOT NULL
			);`,
			`CREATE INDEX IF NOT EXISTS idx_estimate_runs_created ON estimate_runs(created_at);`,
		},
	},
	{
		version: 6,
		stmts: []string{
			`CREATE TABLE IF NOT EXISTS simulation_runs (
				id TEXT PRIMARY KEY,
				deployment_id TEXT NOT NULL,
				cluster_id TEXT NOT NULL,
				namespace TEXT NOT NULL DEFAULT '',
				status TEXT NOT NULL,
				runner_pod_name TEXT NOT NULL DEFAULT '',
				config_json TEXT NOT NULL,
				client_metrics_json TEXT NOT NULL DEFAULT '{}',
				artifacts_json TEXT NOT NULL DEFAULT '[]',
				failure_detail TEXT NOT NULL DEFAULT '',
				started_at TEXT NOT NULL DEFAULT '',
				finished_at TEXT NOT NULL DEFAULT '',
				created_at TEXT NOT NULL
			);`,
			`CREATE INDEX IF NOT EXISTS idx_simulation_runs_deployment ON simulation_runs(deployment_id);`,
		},
	},
	{
		version: 7,
		stmts: []string{
			`CREATE TABLE IF NOT EXISTS api_tokens (
				id TEXT PRIMARY KEY,
				name TEXT NOT NULL,
				prefix TEXT NOT NULL UNIQUE,
				secret_hash TEXT NOT NULL,
				expires_at TEXT NOT NULL DEFAULT '',
				last_used_at TEXT NOT NULL DEFAULT '',
				revoked_at TEXT NOT NULL DEFAULT '',
				created_at TEXT NOT NULL
			);`,
			`CREATE INDEX IF NOT EXISTS idx_api_tokens_prefix ON api_tokens(prefix);`,
		},
	},
	{
		version: 8,
		stmts: []string{
			`CREATE INDEX IF NOT EXISTS idx_deployments_plan_id ON deployments(plan_id);`,
			`CREATE INDEX IF NOT EXISTS idx_deployment_plans_created ON deployment_plans(created_at);`,
		},
		columns: []columnAddition{
			{
				table:  "deployment_plans",
				column: "name",
				stmt:   `ALTER TABLE deployment_plans ADD COLUMN name TEXT NOT NULL DEFAULT '';`,
			},
			{
				table:  "deployment_plans",
				column: "status",
				stmt:   `ALTER TABLE deployment_plans ADD COLUMN status TEXT NOT NULL DEFAULT 'planned';`,
			},
			{
				table:  "deployment_plans",
				column: "deployment_id",
				stmt:   `ALTER TABLE deployment_plans ADD COLUMN deployment_id TEXT NOT NULL DEFAULT '';`,
			},
			{
				table:  "deployment_plans",
				column: "estimate_run_id",
				stmt:   `ALTER TABLE deployment_plans ADD COLUMN estimate_run_id TEXT NOT NULL DEFAULT '';`,
			},
			{
				table:  "deployment_plans",
				column: "workload_json",
				stmt:   `ALTER TABLE deployment_plans ADD COLUMN workload_json TEXT NOT NULL DEFAULT '{}';`,
			},
			{
				table:  "deployment_plans",
				column: "candidates_json",
				stmt:   `ALTER TABLE deployment_plans ADD COLUMN candidates_json TEXT NOT NULL DEFAULT '[]';`,
			},
			{
				table:  "deployment_plans",
				column: "selected_candidate_id",
				stmt:   `ALTER TABLE deployment_plans ADD COLUMN selected_candidate_id TEXT NOT NULL DEFAULT '';`,
			},
			{
				table:  "deployment_plans",
				column: "updated_at",
				stmt:   `ALTER TABLE deployment_plans ADD COLUMN updated_at TEXT NOT NULL DEFAULT '';`,
			},
		},
	},
	{
		version: 9,
		stmts: []string{
			`CREATE TABLE IF NOT EXISTS model_catalog_entries (
				id TEXT PRIMARY KEY,
				name TEXT NOT NULL,
				repo_id TEXT NOT NULL UNIQUE,
				publisher TEXT NOT NULL DEFAULT '',
				task TEXT NOT NULL DEFAULT '',
				dtype TEXT NOT NULL DEFAULT '',
				weight_gib REAL NOT NULL DEFAULT 0,
				context_length INTEGER NOT NULL DEFAULT 0,
				max_output_tokens INTEGER NOT NULL DEFAULT 0,
				parameters_b REAL NOT NULL DEFAULT 0,
				input_types_json TEXT NOT NULL DEFAULT '[]',
				output_types_json TEXT NOT NULL DEFAULT '[]',
				default_engine TEXT NOT NULL DEFAULT '',
				default_preset TEXT NOT NULL DEFAULT '',
				created_at TEXT NOT NULL,
				updated_at TEXT NOT NULL
			);`,
			`CREATE INDEX IF NOT EXISTS idx_model_catalog_entries_repo_id ON model_catalog_entries(repo_id);`,
			`CREATE INDEX IF NOT EXISTS idx_model_catalog_entries_created ON model_catalog_entries(created_at);`,
		},
	},
}

// NewSQLiteStore opens or creates a SQLite database at dbPath and runs pending migrations.
func NewSQLiteStore(ctx context.Context, dbPath string) (*SQLiteStore, error) {
	if dbPath == "" {
		return nil, errors.New("sqlite db path is required")
	}
	if dbPath != ":memory:" {
		dir := filepath.Dir(dbPath)
		if dir != "" && dir != "." {
			if err := os.MkdirAll(dir, 0o750); err != nil {
				return nil, fmt.Errorf("create sqlite dir: %w", err)
			}
		}
	}

	db, err := sql.Open("sqlite", dbPath)
	if err != nil {
		return nil, fmt.Errorf("open sqlite: %w", err)
	}
	// Single open connection avoids SQLITE_BUSY contention on concurrent writes.
	db.SetMaxOpenConns(1)

	if err := db.PingContext(ctx); err != nil {
		_ = db.Close()
		return nil, fmt.Errorf("ping sqlite: %w", err)
	}

	pragmas := []string{
		`PRAGMA journal_mode=WAL;`,
		`PRAGMA busy_timeout=5000;`,
		`PRAGMA foreign_keys=ON;`,
	}
	for _, p := range pragmas {
		if _, err := db.ExecContext(ctx, p); err != nil {
			_ = db.Close()
			return nil, fmt.Errorf("apply sqlite pragma %q: %w", p, err)
		}
	}

	if dbPath != ":memory:" {
		_ = os.Chmod(dbPath, 0o600)
	}

	s := &SQLiteStore{db: db}
	if err := s.migrate(ctx); err != nil {
		_ = db.Close()
		return nil, err
	}
	return s, nil
}

func (s *SQLiteStore) migrate(ctx context.Context) error {
	if _, err := s.db.ExecContext(ctx, `
		CREATE TABLE IF NOT EXISTS schema_migrations (
			version INTEGER PRIMARY KEY,
			applied_at TEXT NOT NULL
		);
	`); err != nil {
		return fmt.Errorf("init schema_migrations: %w", err)
	}

	for _, m := range sqliteMigrations {
		var exists int
		err := s.db.QueryRowContext(ctx, `SELECT COUNT(1) FROM schema_migrations WHERE version = ?`, m.version).Scan(&exists)
		if err != nil {
			return fmt.Errorf("check migration %d: %w", m.version, err)
		}
		if exists > 0 {
			continue
		}

		tx, err := s.db.BeginTx(ctx, nil)
		if err != nil {
			return fmt.Errorf("begin migration %d: %w", m.version, err)
		}
		for _, stmt := range m.stmts {
			if _, err := tx.ExecContext(ctx, stmt); err != nil {
				_ = tx.Rollback()
				return fmt.Errorf("execute migration %d: %w", m.version, err)
			}
		}
		for _, col := range m.columns {
			present, err := columnExists(ctx, tx, col.table, col.column)
			if err != nil {
				_ = tx.Rollback()
				return fmt.Errorf("check column %s.%s in migration %d: %w", col.table, col.column, m.version, err)
			}
			if present {
				continue
			}
			if _, err := tx.ExecContext(ctx, col.stmt); err != nil {
				_ = tx.Rollback()
				return fmt.Errorf("add column %s.%s in migration %d: %w", col.table, col.column, m.version, err)
			}
		}
		if _, err := tx.ExecContext(ctx,
			`INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)`,
			m.version, time.Now().UTC().Format(time.RFC3339Nano),
		); err != nil {
			_ = tx.Rollback()
			return fmt.Errorf("record migration %d: %w", m.version, err)
		}
		if err := tx.Commit(); err != nil {
			return fmt.Errorf("commit migration %d: %w", m.version, err)
		}
	}
	return nil
}

// SchemaVersion returns the highest applied migration version.
func (s *SQLiteStore) SchemaVersion(ctx context.Context) (int, error) {
	var v sql.NullInt64
	if err := s.db.QueryRowContext(ctx, `SELECT MAX(version) FROM schema_migrations`).Scan(&v); err != nil {
		return 0, err
	}
	if !v.Valid {
		return 0, nil
	}
	return int(v.Int64), nil
}

func (s *SQLiteStore) ListClusters(ctx context.Context) ([]ClusterRecord, error) {
	rows, err := s.db.QueryContext(ctx, `
		SELECT id, name, description, kubeconfig_set, kubeconfig, ready, k8s_version, gpus_json, node_summary_json, inventory_level, warnings_json, created_at
		FROM clusters
		ORDER BY created_at DESC
	`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	out := make([]ClusterRecord, 0)
	for rows.Next() {
		c, err := scanCluster(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, c)
	}
	return out, rows.Err()
}

func (s *SQLiteStore) GetCluster(ctx context.Context, id string) (ClusterRecord, bool, error) {
	row := s.db.QueryRowContext(ctx, `
		SELECT id, name, description, kubeconfig_set, kubeconfig, ready, k8s_version, gpus_json, node_summary_json, inventory_level, warnings_json, created_at
		FROM clusters
		WHERE id = ?
	`, id)
	c, err := scanCluster(row)
	if errors.Is(err, sql.ErrNoRows) {
		return ClusterRecord{}, false, nil
	}
	if err != nil {
		return ClusterRecord{}, false, err
	}
	return c, true, nil
}

func (s *SQLiteStore) SaveCluster(ctx context.Context, c ClusterRecord) error {
	normalized := cloneCluster(c)
	gpusJSON, err := json.Marshal(normalized.GPUs)
	if err != nil {
		return fmt.Errorf("marshal gpus: %w", err)
	}
	summaryJSON, err := json.Marshal(normalized.NodeSummary)
	if err != nil {
		return fmt.Errorf("marshal node_summary: %w", err)
	}
	warningsJSON, err := json.Marshal(normalized.Warnings)
	if err != nil {
		return fmt.Errorf("marshal warnings: %w", err)
	}
	_, err = s.db.ExecContext(ctx, `
		INSERT INTO clusters (id, name, description, kubeconfig_set, kubeconfig, ready, k8s_version, gpus_json, node_summary_json, inventory_level, warnings_json, created_at)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
		ON CONFLICT(id) DO UPDATE SET
			name = excluded.name,
			description = excluded.description,
			kubeconfig_set = excluded.kubeconfig_set,
			kubeconfig = excluded.kubeconfig,
			ready = excluded.ready,
			k8s_version = excluded.k8s_version,
			gpus_json = excluded.gpus_json,
			node_summary_json = excluded.node_summary_json,
			inventory_level = excluded.inventory_level,
			warnings_json = excluded.warnings_json,
			created_at = excluded.created_at
	`,
		normalized.ID,
		normalized.Name,
		normalized.Description,
		boolToInt(normalized.KubeconfigSet),
		normalized.Kubeconfig,
		boolToInt(normalized.Ready),
		normalized.K8sVersion,
		string(gpusJSON),
		string(summaryJSON),
		normalized.InventoryLevel,
		string(warningsJSON),
		normalized.CreatedAt.UTC().Format(time.RFC3339Nano),
	)
	return err
}

func (s *SQLiteStore) DeleteCluster(ctx context.Context, id string) (bool, error) {
	res, err := s.db.ExecContext(ctx, `DELETE FROM clusters WHERE id = ?`, id)
	if err != nil {
		return false, err
	}
	n, err := res.RowsAffected()
	return n > 0, err
}

func (s *SQLiteStore) ListDeployments(ctx context.Context) ([]DeploymentRecord, error) {
	rows, err := s.db.QueryContext(ctx, `
		SELECT id, name, cluster_id, namespace, model, preset, engine, replicas, tensor_parallel_size, roles_json, autoscaling_json, plan_id, volume_id, status, endpoint_url, manifest, created_at
		FROM deployments
		ORDER BY created_at DESC
	`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	out := make([]DeploymentRecord, 0)
	for rows.Next() {
		d, err := scanDeployment(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, d)
	}
	return out, rows.Err()
}

func (s *SQLiteStore) GetDeployment(ctx context.Context, id string) (DeploymentRecord, bool, error) {
	row := s.db.QueryRowContext(ctx, `
		SELECT id, name, cluster_id, namespace, model, preset, engine, replicas, tensor_parallel_size, roles_json, autoscaling_json, plan_id, volume_id, status, endpoint_url, manifest, created_at
		FROM deployments
		WHERE id = ?
	`, id)
	d, err := scanDeployment(row)
	if errors.Is(err, sql.ErrNoRows) {
		return DeploymentRecord{}, false, nil
	}
	if err != nil {
		return DeploymentRecord{}, false, err
	}
	return d, true, nil
}

func (s *SQLiteStore) SaveDeployment(ctx context.Context, d DeploymentRecord) error {
	rolesJSON := "{}"
	if d.Roles != nil {
		b, err := json.Marshal(d.Roles)
		if err != nil {
			return fmt.Errorf("marshal roles: %w", err)
		}
		rolesJSON = string(b)
	}
	autoscalingJSON := "{}"
	if d.Autoscaling != nil {
		b, err := json.Marshal(d.Autoscaling)
		if err != nil {
			return fmt.Errorf("marshal autoscaling: %w", err)
		}
		autoscalingJSON = string(b)
	}
	_, err := s.db.ExecContext(ctx, `
		INSERT INTO deployments (id, name, cluster_id, namespace, model, preset, engine, replicas, tensor_parallel_size, roles_json, autoscaling_json, plan_id, volume_id, status, endpoint_url, manifest, created_at)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
		ON CONFLICT(id) DO UPDATE SET
			name = excluded.name,
			cluster_id = excluded.cluster_id,
			namespace = excluded.namespace,
			model = excluded.model,
			preset = excluded.preset,
			engine = excluded.engine,
			replicas = excluded.replicas,
			tensor_parallel_size = excluded.tensor_parallel_size,
			roles_json = excluded.roles_json,
			autoscaling_json = excluded.autoscaling_json,
			plan_id = excluded.plan_id,
			volume_id = excluded.volume_id,
			status = excluded.status,
			endpoint_url = excluded.endpoint_url,
			manifest = excluded.manifest,
			created_at = excluded.created_at
	`,
		d.ID,
		d.Name,
		d.ClusterID,
		d.Namespace,
		d.Model,
		d.Preset,
		d.Engine,
		d.Replicas,
		d.TensorPar,
		rolesJSON,
		autoscalingJSON,
		d.PlanID,
		d.ModelCacheVolumeID,
		d.Status,
		d.EndpointURL,
		d.Manifest,
		d.CreatedAt.UTC().Format(time.RFC3339Nano),
	)
	return err
}

func (s *SQLiteStore) DeleteDeployment(ctx context.Context, id string) (bool, error) {
	res, err := s.db.ExecContext(ctx, `DELETE FROM deployments WHERE id = ?`, id)
	if err != nil {
		return false, err
	}
	n, err := res.RowsAffected()
	return n > 0, err
}

func (s *SQLiteStore) CreateDeploymentPlan(ctx context.Context, p DeploymentPlan) error {
	norm := cloneDeploymentPlan(p)
	_, err := s.db.ExecContext(ctx, `
		INSERT INTO deployment_plans (
			id, cluster_id, name, status, deployment_id, estimate_run_id,
			digest, request_json, manifest, preflight_json, capacity_json,
			workload_json, candidates_json, selected_candidate_id,
			created_at, expires_at, updated_at
		)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
	`,
		norm.ID,
		norm.ClusterID,
		norm.Name,
		norm.Status,
		norm.DeploymentID,
		norm.EstimateRunID,
		norm.Digest,
		norm.RequestJSON,
		norm.Manifest,
		norm.PreflightJSON,
		norm.CapacityJSON,
		norm.WorkloadJSON,
		norm.CandidatesJSON,
		norm.SelectedCandidateID,
		norm.CreatedAt.UTC().Format(sqlitePlanTimeLayout),
		norm.ExpiresAt.UTC().Format(sqlitePlanTimeLayout),
		norm.UpdatedAt,
	)
	return err
}

func (s *SQLiteStore) GetDeploymentPlan(ctx context.Context, id string) (DeploymentPlan, bool, error) {
	row := s.db.QueryRowContext(ctx, `
		SELECT id, cluster_id, name, status, deployment_id, estimate_run_id,
		       digest, request_json, manifest, preflight_json, capacity_json,
		       workload_json, candidates_json, selected_candidate_id,
		       created_at, expires_at, updated_at
		FROM deployment_plans
		WHERE id = ?
	`, id)
	p, err := scanDeploymentPlan(row)
	if errors.Is(err, sql.ErrNoRows) {
		return DeploymentPlan{}, false, nil
	}
	if err != nil {
		return DeploymentPlan{}, false, err
	}
	return p, true, nil
}

func (s *SQLiteStore) ListDeploymentPlans(ctx context.Context, clusterID string, limit int) ([]DeploymentPlan, error) {
	filter := strings.TrimSpace(clusterID)
	limit = normalizeDeploymentPlanLimit(limit)

	var (
		rows *sql.Rows
		err  error
	)
	if filter != "" {
		rows, err = s.db.QueryContext(ctx, `
			SELECT id, cluster_id, name, status, deployment_id, estimate_run_id,
			       digest, request_json, manifest, preflight_json, capacity_json,
			       workload_json, candidates_json, selected_candidate_id,
			       created_at, expires_at, updated_at
			FROM deployment_plans
			WHERE cluster_id = ?
			ORDER BY created_at DESC, id DESC
			LIMIT ?
		`, filter, limit)
	} else {
		rows, err = s.db.QueryContext(ctx, `
			SELECT id, cluster_id, name, status, deployment_id, estimate_run_id,
			       digest, request_json, manifest, preflight_json, capacity_json,
			       workload_json, candidates_json, selected_candidate_id,
			       created_at, expires_at, updated_at
			FROM deployment_plans
			ORDER BY created_at DESC, id DESC
			LIMIT ?
		`, limit)
	}
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	out := make([]DeploymentPlan, 0)
	for rows.Next() {
		p, err := scanDeploymentPlan(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, p)
	}
	return out, rows.Err()
}

func (s *SQLiteStore) UpdateDeploymentPlan(ctx context.Context, p DeploymentPlan) (bool, error) {
	norm := cloneDeploymentPlan(p)
	res, err := s.db.ExecContext(ctx, `
		UPDATE deployment_plans
		SET name = ?, status = ?, deployment_id = ?, estimate_run_id = ?,
		    workload_json = ?, candidates_json = ?, selected_candidate_id = ?,
		    updated_at = ?
		WHERE id = ?
	`,
		norm.Name,
		norm.Status,
		norm.DeploymentID,
		norm.EstimateRunID,
		norm.WorkloadJSON,
		norm.CandidatesJSON,
		norm.SelectedCandidateID,
		norm.UpdatedAt,
		norm.ID,
	)
	if err != nil {
		return false, err
	}
	n, err := res.RowsAffected()
	return n > 0, err
}

func (s *SQLiteStore) GetDeploymentStatusesByIDs(ctx context.Context, ids []string) (map[string]string, error) {
	out := make(map[string]string)
	unique := dedupeNonEmptyStrings(ids)
	if len(unique) == 0 {
		return out, nil
	}
	const chunkSize = 500
	for start := 0; start < len(unique); start += chunkSize {
		end := start + chunkSize
		if end > len(unique) {
			end = len(unique)
		}
		batch := unique[start:end]
		placeholders := make([]string, len(batch))
		args := make([]any, len(batch))
		for i, id := range batch {
			placeholders[i] = "?"
			args[i] = id
		}
		query := fmt.Sprintf(`SELECT id, status FROM deployments WHERE id IN (%s)`, strings.Join(placeholders, ","))
		rows, err := s.db.QueryContext(ctx, query, args...)
		if err != nil {
			return nil, err
		}
		for rows.Next() {
			var id, status string
			if err := rows.Scan(&id, &status); err != nil {
				_ = rows.Close()
				return nil, err
			}
			out[id] = status
		}
		if err := rows.Err(); err != nil {
			_ = rows.Close()
			return nil, err
		}
		if err := rows.Close(); err != nil {
			return nil, err
		}
	}
	return out, nil
}

func (s *SQLiteStore) ListVolumes(ctx context.Context) ([]VolumeRecord, error) {
	rows, err := s.db.QueryContext(ctx, `
		SELECT id, cluster_id, name, kind, namespace, capacity, path, status, last_scan_at, created_at
		FROM volumes
		ORDER BY created_at DESC
	`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	out := make([]VolumeRecord, 0)
	for rows.Next() {
		v, err := scanVolume(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, v)
	}
	return out, rows.Err()
}

func (s *SQLiteStore) GetVolume(ctx context.Context, id string) (VolumeRecord, bool, error) {
	row := s.db.QueryRowContext(ctx, `
		SELECT id, cluster_id, name, kind, namespace, capacity, path, status, last_scan_at, created_at
		FROM volumes
		WHERE id = ?
	`, id)
	v, err := scanVolume(row)
	if errors.Is(err, sql.ErrNoRows) {
		return VolumeRecord{}, false, nil
	}
	if err != nil {
		return VolumeRecord{}, false, err
	}
	return v, true, nil
}

func (s *SQLiteStore) SaveVolume(ctx context.Context, v VolumeRecord) error {
	norm := cloneVolume(v)
	_, err := s.db.ExecContext(ctx, `
		INSERT INTO volumes (id, cluster_id, name, kind, namespace, capacity, path, status, last_scan_at, created_at)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
		ON CONFLICT(id) DO UPDATE SET
			cluster_id = excluded.cluster_id,
			name = excluded.name,
			kind = excluded.kind,
			namespace = excluded.namespace,
			capacity = excluded.capacity,
			path = excluded.path,
			status = excluded.status,
			last_scan_at = excluded.last_scan_at,
			created_at = excluded.created_at
	`,
		norm.ID,
		norm.ClusterID,
		norm.Name,
		norm.Kind,
		norm.Namespace,
		norm.Capacity,
		norm.Path,
		norm.Status,
		norm.LastScanAt,
		norm.CreatedAt.UTC().Format(time.RFC3339Nano),
	)
	return err
}

func (s *SQLiteStore) UpdateVolume(ctx context.Context, v VolumeRecord) (bool, error) {
	norm := cloneVolume(v)
	res, err := s.db.ExecContext(ctx, `
		UPDATE volumes
		SET cluster_id = ?, name = ?, kind = ?, namespace = ?, capacity = ?, path = ?, status = ?, last_scan_at = ?, created_at = ?
		WHERE id = ?
	`,
		norm.ClusterID,
		norm.Name,
		norm.Kind,
		norm.Namespace,
		norm.Capacity,
		norm.Path,
		norm.Status,
		norm.LastScanAt,
		norm.CreatedAt.UTC().Format(time.RFC3339Nano),
		norm.ID,
	)
	if err != nil {
		return false, err
	}
	n, err := res.RowsAffected()
	return n > 0, err
}

func (s *SQLiteStore) DeleteVolume(ctx context.Context, id string) (bool, error) {
	res, err := s.db.ExecContext(ctx, `DELETE FROM volumes WHERE id = ?`, id)
	if err != nil {
		return false, err
	}
	n, err := res.RowsAffected()
	return n > 0, err
}

func (s *SQLiteStore) ListModelCache(ctx context.Context) ([]ModelCacheRecord, error) {
	rows, err := s.db.QueryContext(ctx, `
		SELECT id, cluster_id, volume_id, repo_id, revision, status, job_name, size_bytes, failure_detail, scanned_nodes_json, updated_at, created_at
		FROM model_cache
		ORDER BY created_at DESC
	`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	out := make([]ModelCacheRecord, 0)
	for rows.Next() {
		m, err := scanModelCache(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, m)
	}
	return out, rows.Err()
}

func (s *SQLiteStore) GetModelCache(ctx context.Context, id string) (ModelCacheRecord, bool, error) {
	row := s.db.QueryRowContext(ctx, `
		SELECT id, cluster_id, volume_id, repo_id, revision, status, job_name, size_bytes, failure_detail, scanned_nodes_json, updated_at, created_at
		FROM model_cache
		WHERE id = ?
	`, id)
	m, err := scanModelCache(row)
	if errors.Is(err, sql.ErrNoRows) {
		return ModelCacheRecord{}, false, nil
	}
	if err != nil {
		return ModelCacheRecord{}, false, err
	}
	return m, true, nil
}

func (s *SQLiteStore) SaveModelCache(ctx context.Context, m ModelCacheRecord) error {
	norm := cloneModelCache(m)
	nodesJSON, err := json.Marshal(norm.ScannedNodes)
	if err != nil {
		return fmt.Errorf("marshal scanned_nodes: %w", err)
	}
	_, err = s.db.ExecContext(ctx, `
		INSERT INTO model_cache (id, cluster_id, volume_id, repo_id, revision, status, job_name, size_bytes, failure_detail, scanned_nodes_json, updated_at, created_at)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
		ON CONFLICT(id) DO UPDATE SET
			cluster_id = excluded.cluster_id,
			volume_id = excluded.volume_id,
			repo_id = excluded.repo_id,
			revision = excluded.revision,
			status = excluded.status,
			job_name = excluded.job_name,
			size_bytes = excluded.size_bytes,
			failure_detail = excluded.failure_detail,
			scanned_nodes_json = excluded.scanned_nodes_json,
			updated_at = excluded.updated_at,
			created_at = excluded.created_at
	`,
		norm.ID,
		norm.ClusterID,
		norm.VolumeID,
		norm.RepoID,
		norm.Revision,
		norm.Status,
		norm.JobName,
		norm.SizeBytes,
		norm.FailureDetail,
		string(nodesJSON),
		norm.UpdatedAt,
		norm.CreatedAt.UTC().Format(time.RFC3339Nano),
	)
	return err
}

func (s *SQLiteStore) UpdateModelCache(ctx context.Context, m ModelCacheRecord) (bool, error) {
	norm := cloneModelCache(m)
	nodesJSON, err := json.Marshal(norm.ScannedNodes)
	if err != nil {
		return false, fmt.Errorf("marshal scanned_nodes: %w", err)
	}
	res, err := s.db.ExecContext(ctx, `
		UPDATE model_cache
		SET cluster_id = ?, volume_id = ?, repo_id = ?, revision = ?, status = ?, job_name = ?, size_bytes = ?, failure_detail = ?, scanned_nodes_json = ?, updated_at = ?, created_at = ?
		WHERE id = ?
	`,
		norm.ClusterID,
		norm.VolumeID,
		norm.RepoID,
		norm.Revision,
		norm.Status,
		norm.JobName,
		norm.SizeBytes,
		norm.FailureDetail,
		string(nodesJSON),
		norm.UpdatedAt,
		norm.CreatedAt.UTC().Format(time.RFC3339Nano),
		norm.ID,
	)
	if err != nil {
		return false, err
	}
	n, err := res.RowsAffected()
	return n > 0, err
}

func (s *SQLiteStore) DeleteModelCache(ctx context.Context, id string) (bool, error) {
	res, err := s.db.ExecContext(ctx, `DELETE FROM model_cache WHERE id = ?`, id)
	if err != nil {
		return false, err
	}
	n, err := res.RowsAffected()
	return n > 0, err
}

func (s *SQLiteStore) CreateEstimateRun(ctx context.Context, run EstimateRun) error {
	norm := cloneEstimateRun(run)
	_, err := s.db.ExecContext(ctx, `
		INSERT INTO estimate_runs (id, kind, cluster_id, model, request_json, result_json, status, runtime_profile, engine_version, error_detail, created_at)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
		ON CONFLICT(id) DO UPDATE SET
			kind = excluded.kind,
			cluster_id = excluded.cluster_id,
			model = excluded.model,
			request_json = excluded.request_json,
			result_json = excluded.result_json,
			status = excluded.status,
			runtime_profile = excluded.runtime_profile,
			engine_version = excluded.engine_version,
			error_detail = excluded.error_detail,
			created_at = excluded.created_at
	`,
		norm.ID,
		norm.Kind,
		norm.ClusterID,
		norm.Model,
		norm.RequestJSON,
		norm.ResultJSON,
		norm.Status,
		norm.RuntimeProfile,
		norm.EngineVersion,
		norm.ErrorDetail,
		norm.CreatedAt.UTC().Format(time.RFC3339Nano),
	)
	return err
}

func (s *SQLiteStore) GetEstimateRun(ctx context.Context, id string) (EstimateRun, bool, error) {
	row := s.db.QueryRowContext(ctx, `
		SELECT id, kind, cluster_id, model, request_json, result_json, status, runtime_profile, engine_version, error_detail, created_at
		FROM estimate_runs
		WHERE id = ?
	`, id)
	r, err := scanEstimateRun(row)
	if errors.Is(err, sql.ErrNoRows) {
		return EstimateRun{}, false, nil
	}
	if err != nil {
		return EstimateRun{}, false, err
	}
	return r, true, nil
}

func (s *SQLiteStore) ListEstimateRuns(ctx context.Context) ([]EstimateRun, error) {
	rows, err := s.db.QueryContext(ctx, `
		SELECT id, kind, cluster_id, model, request_json, result_json, status, runtime_profile, engine_version, error_detail, created_at
		FROM estimate_runs
		ORDER BY created_at DESC, id DESC
	`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	out := make([]EstimateRun, 0)
	for rows.Next() {
		r, err := scanEstimateRun(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, r)
	}
	return out, rows.Err()
}

func (s *SQLiteStore) CreateSimulationRun(ctx context.Context, r SimulationRun) error {
	norm := cloneSimulationRun(r)
	cfgJSON, err := json.Marshal(norm.Config)
	if err != nil {
		return fmt.Errorf("marshal simulation config: %w", err)
	}
	metricsJSON := "{}"
	if norm.ClientMetrics != nil {
		b, err := json.Marshal(norm.ClientMetrics)
		if err != nil {
			return fmt.Errorf("marshal simulation client_metrics: %w", err)
		}
		metricsJSON = string(b)
	}
	artifactsJSON, err := json.Marshal(norm.Artifacts)
	if err != nil {
		return fmt.Errorf("marshal simulation artifacts: %w", err)
	}
	_, err = s.db.ExecContext(ctx, `
		INSERT INTO simulation_runs (
			id, deployment_id, cluster_id, namespace, status, runner_pod_name,
			config_json, client_metrics_json, artifacts_json, failure_detail,
			started_at, finished_at, created_at
		)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
		ON CONFLICT(id) DO UPDATE SET
			deployment_id = excluded.deployment_id,
			cluster_id = excluded.cluster_id,
			namespace = excluded.namespace,
			status = excluded.status,
			runner_pod_name = excluded.runner_pod_name,
			config_json = excluded.config_json,
			client_metrics_json = excluded.client_metrics_json,
			artifacts_json = excluded.artifacts_json,
			failure_detail = excluded.failure_detail,
			started_at = excluded.started_at,
			finished_at = excluded.finished_at,
			created_at = excluded.created_at
	`,
		norm.ID,
		norm.DeploymentID,
		norm.ClusterID,
		norm.Namespace,
		norm.Status,
		norm.RunnerPodName,
		string(cfgJSON),
		metricsJSON,
		string(artifactsJSON),
		norm.FailureDetail,
		norm.StartedAt,
		norm.FinishedAt,
		norm.CreatedAt.UTC().Format(time.RFC3339Nano),
	)
	return err
}

func (s *SQLiteStore) GetSimulationRun(ctx context.Context, id string) (SimulationRun, bool, error) {
	row := s.db.QueryRowContext(ctx, `
		SELECT id, deployment_id, cluster_id, namespace, status, runner_pod_name,
		       config_json, client_metrics_json, artifacts_json, failure_detail,
		       started_at, finished_at, created_at
		FROM simulation_runs
		WHERE id = ?
	`, id)
	r, err := scanSimulationRun(row)
	if errors.Is(err, sql.ErrNoRows) {
		return SimulationRun{}, false, nil
	}
	if err != nil {
		return SimulationRun{}, false, err
	}
	return r, true, nil
}

func (s *SQLiteStore) ListSimulationRuns(ctx context.Context) ([]SimulationRun, error) {
	rows, err := s.db.QueryContext(ctx, `
		SELECT id, deployment_id, cluster_id, namespace, status, runner_pod_name,
		       config_json, client_metrics_json, artifacts_json, failure_detail,
		       started_at, finished_at, created_at
		FROM simulation_runs
		ORDER BY created_at DESC
	`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	out := make([]SimulationRun, 0)
	for rows.Next() {
		r, err := scanSimulationRun(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, r)
	}
	return out, rows.Err()
}

func (s *SQLiteStore) UpdateSimulationRun(ctx context.Context, r SimulationRun) (bool, error) {
	norm := cloneSimulationRun(r)
	cfgJSON, err := json.Marshal(norm.Config)
	if err != nil {
		return false, fmt.Errorf("marshal simulation config: %w", err)
	}
	metricsJSON := "{}"
	if norm.ClientMetrics != nil {
		b, err := json.Marshal(norm.ClientMetrics)
		if err != nil {
			return false, fmt.Errorf("marshal simulation client_metrics: %w", err)
		}
		metricsJSON = string(b)
	}
	artifactsJSON, err := json.Marshal(norm.Artifacts)
	if err != nil {
		return false, fmt.Errorf("marshal simulation artifacts: %w", err)
	}
	res, err := s.db.ExecContext(ctx, `
		UPDATE simulation_runs
		SET deployment_id = ?, cluster_id = ?, namespace = ?, status = ?, runner_pod_name = ?,
		    config_json = ?, client_metrics_json = ?, artifacts_json = ?, failure_detail = ?,
		    started_at = ?, finished_at = ?, created_at = ?
		WHERE id = ?
	`,
		norm.DeploymentID,
		norm.ClusterID,
		norm.Namespace,
		norm.Status,
		norm.RunnerPodName,
		string(cfgJSON),
		metricsJSON,
		string(artifactsJSON),
		norm.FailureDetail,
		norm.StartedAt,
		norm.FinishedAt,
		norm.CreatedAt.UTC().Format(time.RFC3339Nano),
		norm.ID,
	)
	if err != nil {
		return false, err
	}
	n, err := res.RowsAffected()
	return n > 0, err
}

func (s *SQLiteStore) DeleteSimulationRun(ctx context.Context, id string) (bool, error) {
	res, err := s.db.ExecContext(ctx, `DELETE FROM simulation_runs WHERE id = ?`, id)
	if err != nil {
		return false, err
	}
	n, err := res.RowsAffected()
	return n > 0, err
}

func (s *SQLiteStore) CreateAPIToken(ctx context.Context, tok APIToken) error {
	norm := cloneAPIToken(tok)
	_, err := s.db.ExecContext(ctx, `
		INSERT INTO api_tokens (id, name, prefix, secret_hash, expires_at, last_used_at, revoked_at, created_at)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?)
	`,
		norm.ID,
		norm.Name,
		norm.Prefix,
		norm.SecretHash,
		formatOptionalTime(norm.ExpiresAt),
		formatOptionalTime(norm.LastUsedAt),
		formatOptionalTime(norm.RevokedAt),
		norm.CreatedAt.UTC().Format(time.RFC3339Nano),
	)
	return err
}

func (s *SQLiteStore) ListAPITokens(ctx context.Context) ([]APIToken, error) {
	rows, err := s.db.QueryContext(ctx, `
		SELECT id, name, prefix, secret_hash, expires_at, last_used_at, revoked_at, created_at
		FROM api_tokens
		ORDER BY created_at DESC
	`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	out := make([]APIToken, 0)
	for rows.Next() {
		tok, err := scanAPIToken(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, tok)
	}
	return out, rows.Err()
}

func (s *SQLiteStore) GetAPITokenByPrefix(ctx context.Context, prefix string) (APIToken, bool, error) {
	row := s.db.QueryRowContext(ctx, `
		SELECT id, name, prefix, secret_hash, expires_at, last_used_at, revoked_at, created_at
		FROM api_tokens
		WHERE prefix = ?
	`, prefix)
	tok, err := scanAPIToken(row)
	if errors.Is(err, sql.ErrNoRows) {
		return APIToken{}, false, nil
	}
	if err != nil {
		return APIToken{}, false, err
	}
	return tok, true, nil
}

func (s *SQLiteStore) GetAPIToken(ctx context.Context, id string) (APIToken, bool, error) {
	row := s.db.QueryRowContext(ctx, `
		SELECT id, name, prefix, secret_hash, expires_at, last_used_at, revoked_at, created_at
		FROM api_tokens
		WHERE id = ?
	`, id)
	tok, err := scanAPIToken(row)
	if errors.Is(err, sql.ErrNoRows) {
		return APIToken{}, false, nil
	}
	if err != nil {
		return APIToken{}, false, err
	}
	return tok, true, nil
}

func (s *SQLiteStore) TouchAPIToken(ctx context.Context, id string, usedAt time.Time) error {
	if usedAt.IsZero() {
		usedAt = time.Now().UTC()
	} else {
		usedAt = usedAt.UTC()
	}
	_, err := s.db.ExecContext(ctx, `UPDATE api_tokens SET last_used_at = ? WHERE id = ?`, usedAt.Format(time.RFC3339Nano), id)
	return err
}

func (s *SQLiteStore) RevokeAPIToken(ctx context.Context, id string, revokedAt time.Time) (bool, error) {
	if revokedAt.IsZero() {
		revokedAt = time.Now().UTC()
	} else {
		revokedAt = revokedAt.UTC()
	}
	res, err := s.db.ExecContext(ctx, `
		UPDATE api_tokens
		SET revoked_at = CASE WHEN revoked_at = '' THEN ? ELSE revoked_at END
		WHERE id = ?
	`, revokedAt.Format(time.RFC3339Nano), id)
	if err != nil {
		return false, err
	}
	n, err := res.RowsAffected()
	return n > 0, err
}

func (s *SQLiteStore) ListModelCatalogEntries(ctx context.Context) ([]ModelCatalogEntry, error) {
	rows, err := s.db.QueryContext(ctx, `
		SELECT id, name, repo_id, publisher, task, dtype, weight_gib, context_length, max_output_tokens, parameters_b, input_types_json, output_types_json, default_engine, default_preset, created_at, updated_at
		FROM model_catalog_entries
		ORDER BY created_at DESC, id DESC
	`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	out := make([]ModelCatalogEntry, 0)
	for rows.Next() {
		e, err := scanModelCatalogEntry(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, e)
	}
	return out, rows.Err()
}

func (s *SQLiteStore) GetModelCatalogEntry(ctx context.Context, id string) (ModelCatalogEntry, bool, error) {
	row := s.db.QueryRowContext(ctx, `
		SELECT id, name, repo_id, publisher, task, dtype, weight_gib, context_length, max_output_tokens, parameters_b, input_types_json, output_types_json, default_engine, default_preset, created_at, updated_at
		FROM model_catalog_entries
		WHERE id = ?
	`, id)
	e, err := scanModelCatalogEntry(row)
	if errors.Is(err, sql.ErrNoRows) {
		return ModelCatalogEntry{}, false, nil
	}
	if err != nil {
		return ModelCatalogEntry{}, false, err
	}
	return e, true, nil
}

func (s *SQLiteStore) GetModelCatalogEntryByRepoID(ctx context.Context, repoID string) (ModelCatalogEntry, bool, error) {
	key := strings.TrimSpace(repoID)
	if key == "" {
		return ModelCatalogEntry{}, false, nil
	}
	row := s.db.QueryRowContext(ctx, `
		SELECT id, name, repo_id, publisher, task, dtype, weight_gib, context_length, max_output_tokens, parameters_b, input_types_json, output_types_json, default_engine, default_preset, created_at, updated_at
		FROM model_catalog_entries
		WHERE repo_id = ?
	`, key)
	e, err := scanModelCatalogEntry(row)
	if errors.Is(err, sql.ErrNoRows) {
		return ModelCatalogEntry{}, false, nil
	}
	if err != nil {
		return ModelCatalogEntry{}, false, err
	}
	return e, true, nil
}

func (s *SQLiteStore) CreateModelCatalogEntry(ctx context.Context, e ModelCatalogEntry) (ModelCatalogEntry, error) {
	norm := cloneModelCatalogEntry(e)
	inputJSON, err := json.Marshal(norm.InputTypes)
	if err != nil {
		return ModelCatalogEntry{}, fmt.Errorf("marshal input_types: %w", err)
	}
	outputJSON, err := json.Marshal(norm.OutputTypes)
	if err != nil {
		return ModelCatalogEntry{}, fmt.Errorf("marshal output_types: %w", err)
	}
	_, err = s.db.ExecContext(ctx, `
		INSERT INTO model_catalog_entries (
			id, name, repo_id, publisher, task, dtype, weight_gib,
			context_length, max_output_tokens, parameters_b,
			input_types_json, output_types_json, default_engine, default_preset,
			created_at, updated_at
		)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
	`,
		norm.ID,
		norm.Name,
		norm.RepoID,
		norm.Publisher,
		norm.Task,
		norm.Dtype,
		norm.WeightGiB,
		norm.ContextLength,
		norm.MaxOutputTokens,
		norm.ParametersB,
		string(inputJSON),
		string(outputJSON),
		norm.DefaultEngine,
		norm.DefaultPreset,
		norm.CreatedAt.UTC().Format(sqlitePlanTimeLayout),
		norm.UpdatedAt.UTC().Format(sqlitePlanTimeLayout),
	)
	if err != nil {
		if isDuplicateRepoIDSQLiteErr(err) {
			return ModelCatalogEntry{}, fmt.Errorf("%w: %s", ErrDuplicateRepoID, norm.RepoID)
		}
		return ModelCatalogEntry{}, err
	}
	return cloneModelCatalogEntry(norm), nil
}

func (s *SQLiteStore) UpdateModelCatalogEntry(ctx context.Context, e ModelCatalogEntry) (ModelCatalogEntry, bool, error) {
	norm := cloneModelCatalogEntry(e)
	if e.UpdatedAt.IsZero() {
		norm.UpdatedAt = time.Now().UTC()
	}
	inputJSON, err := json.Marshal(norm.InputTypes)
	if err != nil {
		return ModelCatalogEntry{}, false, fmt.Errorf("marshal input_types: %w", err)
	}
	outputJSON, err := json.Marshal(norm.OutputTypes)
	if err != nil {
		return ModelCatalogEntry{}, false, fmt.Errorf("marshal output_types: %w", err)
	}
	res, err := s.db.ExecContext(ctx, `
		UPDATE model_catalog_entries
		SET name = ?, repo_id = ?, publisher = ?, task = ?, dtype = ?, weight_gib = ?,
		    context_length = ?, max_output_tokens = ?, parameters_b = ?,
		    input_types_json = ?, output_types_json = ?, default_engine = ?, default_preset = ?,
		    updated_at = ?
		WHERE id = ?
	`,
		norm.Name,
		norm.RepoID,
		norm.Publisher,
		norm.Task,
		norm.Dtype,
		norm.WeightGiB,
		norm.ContextLength,
		norm.MaxOutputTokens,
		norm.ParametersB,
		string(inputJSON),
		string(outputJSON),
		norm.DefaultEngine,
		norm.DefaultPreset,
		norm.UpdatedAt.UTC().Format(sqlitePlanTimeLayout),
		norm.ID,
	)
	if err != nil {
		if isDuplicateRepoIDSQLiteErr(err) {
			return ModelCatalogEntry{}, false, fmt.Errorf("%w: %s", ErrDuplicateRepoID, norm.RepoID)
		}
		return ModelCatalogEntry{}, false, err
	}
	n, err := res.RowsAffected()
	if err != nil || n == 0 {
		return ModelCatalogEntry{}, false, err
	}
	updated, ok, err := s.GetModelCatalogEntry(ctx, norm.ID)
	if err != nil {
		return ModelCatalogEntry{}, false, err
	}
	return updated, ok, nil
}

func (s *SQLiteStore) DeleteModelCatalogEntry(ctx context.Context, id string) (bool, error) {
	res, err := s.db.ExecContext(ctx, `DELETE FROM model_catalog_entries WHERE id = ?`, id)
	if err != nil {
		return false, err
	}
	n, err := res.RowsAffected()
	return n > 0, err
}

func isDuplicateRepoIDSQLiteErr(err error) bool {
	if err == nil {
		return false
	}
	msg := err.Error()
	return strings.Contains(msg, "UNIQUE constraint failed") && strings.Contains(msg, "repo_id")
}

func (s *SQLiteStore) Close() error {
	return s.db.Close()
}

type rowScanner interface {
	Scan(dest ...any) error
}

func scanCluster(row rowScanner) (ClusterRecord, error) {
	var c ClusterRecord
	var kubeconfigSetInt, readyInt int
	var gpusJSON, summaryJSON, warningsJSON, createdRaw string
	if err := row.Scan(
		&c.ID,
		&c.Name,
		&c.Description,
		&kubeconfigSetInt,
		&c.Kubeconfig,
		&readyInt,
		&c.K8sVersion,
		&gpusJSON,
		&summaryJSON,
		&c.InventoryLevel,
		&warningsJSON,
		&createdRaw,
	); err != nil {
		return ClusterRecord{}, err
	}
	c.KubeconfigSet = kubeconfigSetInt != 0
	c.Ready = readyInt != 0
	if err := json.Unmarshal([]byte(gpusJSON), &c.GPUs); err != nil {
		return ClusterRecord{}, fmt.Errorf("unmarshal gpus_json: %w", err)
	}
	if summaryJSON != "" {
		if err := json.Unmarshal([]byte(summaryJSON), &c.NodeSummary); err != nil {
			return ClusterRecord{}, fmt.Errorf("unmarshal node_summary_json: %w", err)
		}
	}
	if warningsJSON != "" {
		if err := json.Unmarshal([]byte(warningsJSON), &c.Warnings); err != nil {
			return ClusterRecord{}, fmt.Errorf("unmarshal warnings_json: %w", err)
		}
	}
	t, err := time.Parse(time.RFC3339Nano, createdRaw)
	if err != nil {
		return ClusterRecord{}, fmt.Errorf("parse cluster created_at: %w", err)
	}
	c.CreatedAt = t
	return cloneCluster(c), nil
}

func columnExists(ctx context.Context, tx *sql.Tx, table, column string) (bool, error) {
	rows, err := tx.QueryContext(ctx, fmt.Sprintf(`PRAGMA table_info(%s);`, table))
	if err != nil {
		return false, err
	}
	defer rows.Close()

	for rows.Next() {
		var cid int
		var name, colType string
		var notNull, pk int
		var dflt sql.NullString
		if err := rows.Scan(&cid, &name, &colType, &notNull, &dflt, &pk); err != nil {
			return false, err
		}
		if name == column {
			return true, nil
		}
	}
	return false, rows.Err()
}

func scanDeploymentPlan(row rowScanner) (DeploymentPlan, error) {
	var p DeploymentPlan
	var createdRaw, expiresRaw string
	if err := row.Scan(
		&p.ID,
		&p.ClusterID,
		&p.Name,
		&p.Status,
		&p.DeploymentID,
		&p.EstimateRunID,
		&p.Digest,
		&p.RequestJSON,
		&p.Manifest,
		&p.PreflightJSON,
		&p.CapacityJSON,
		&p.WorkloadJSON,
		&p.CandidatesJSON,
		&p.SelectedCandidateID,
		&createdRaw,
		&expiresRaw,
		&p.UpdatedAt,
	); err != nil {
		return DeploymentPlan{}, err
	}
	createdAt, err := time.Parse(time.RFC3339Nano, createdRaw)
	if err != nil {
		return DeploymentPlan{}, fmt.Errorf("parse deployment_plan created_at: %w", err)
	}
	expiresAt, err := time.Parse(time.RFC3339Nano, expiresRaw)
	if err != nil {
		return DeploymentPlan{}, fmt.Errorf("parse deployment_plan expires_at: %w", err)
	}
	p.CreatedAt = createdAt
	p.ExpiresAt = expiresAt
	return cloneDeploymentPlan(p), nil
}

func scanDeployment(row rowScanner) (DeploymentRecord, error) {
	var d DeploymentRecord
	var rolesJSON, autoscalingJSON, createdRaw string
	if err := row.Scan(
		&d.ID,
		&d.Name,
		&d.ClusterID,
		&d.Namespace,
		&d.Model,
		&d.Preset,
		&d.Engine,
		&d.Replicas,
		&d.TensorPar,
		&rolesJSON,
		&autoscalingJSON,
		&d.PlanID,
		&d.ModelCacheVolumeID,
		&d.Status,
		&d.EndpointURL,
		&d.Manifest,
		&createdRaw,
	); err != nil {
		return DeploymentRecord{}, err
	}
	if trimmed := strings.TrimSpace(rolesJSON); trimmed != "" && trimmed != "{}" && trimmed != "null" {
		var roles DeploymentRoles
		if err := json.Unmarshal([]byte(trimmed), &roles); err != nil {
			return DeploymentRecord{}, fmt.Errorf("unmarshal roles_json: %w", err)
		}
		d.Roles = &roles
	}
	if trimmed := strings.TrimSpace(autoscalingJSON); trimmed != "" && trimmed != "{}" && trimmed != "null" {
		var as AutoscalingConfig
		if err := json.Unmarshal([]byte(trimmed), &as); err != nil {
			return DeploymentRecord{}, fmt.Errorf("unmarshal autoscaling_json: %w", err)
		}
		d.Autoscaling = &as
	}
	t, err := time.Parse(time.RFC3339Nano, createdRaw)
	if err != nil {
		return DeploymentRecord{}, fmt.Errorf("parse deployment created_at: %w", err)
	}
	d.CreatedAt = t
	return cloneDeployment(d), nil
}

func scanVolume(row rowScanner) (VolumeRecord, error) {
	var v VolumeRecord
	var createdRaw string
	if err := row.Scan(
		&v.ID,
		&v.ClusterID,
		&v.Name,
		&v.Kind,
		&v.Namespace,
		&v.Capacity,
		&v.Path,
		&v.Status,
		&v.LastScanAt,
		&createdRaw,
	); err != nil {
		return VolumeRecord{}, err
	}
	t, err := time.Parse(time.RFC3339Nano, createdRaw)
	if err != nil {
		return VolumeRecord{}, fmt.Errorf("parse volume created_at: %w", err)
	}
	v.CreatedAt = t
	return cloneVolume(v), nil
}

func scanModelCache(row rowScanner) (ModelCacheRecord, error) {
	var m ModelCacheRecord
	var nodesJSON, createdRaw string
	if err := row.Scan(
		&m.ID,
		&m.ClusterID,
		&m.VolumeID,
		&m.RepoID,
		&m.Revision,
		&m.Status,
		&m.JobName,
		&m.SizeBytes,
		&m.FailureDetail,
		&nodesJSON,
		&m.UpdatedAt,
		&createdRaw,
	); err != nil {
		return ModelCacheRecord{}, err
	}
	if strings.TrimSpace(nodesJSON) != "" {
		if err := json.Unmarshal([]byte(nodesJSON), &m.ScannedNodes); err != nil {
			return ModelCacheRecord{}, fmt.Errorf("unmarshal scanned_nodes_json: %w", err)
		}
	}
	t, err := time.Parse(time.RFC3339Nano, createdRaw)
	if err != nil {
		return ModelCacheRecord{}, fmt.Errorf("parse model_cache created_at: %w", err)
	}
	m.CreatedAt = t
	return cloneModelCache(m), nil
}

func scanEstimateRun(row rowScanner) (EstimateRun, error) {
	var r EstimateRun
	var createdRaw string
	if err := row.Scan(
		&r.ID,
		&r.Kind,
		&r.ClusterID,
		&r.Model,
		&r.RequestJSON,
		&r.ResultJSON,
		&r.Status,
		&r.RuntimeProfile,
		&r.EngineVersion,
		&r.ErrorDetail,
		&createdRaw,
	); err != nil {
		return EstimateRun{}, err
	}
	t, err := time.Parse(time.RFC3339Nano, createdRaw)
	if err != nil {
		return EstimateRun{}, fmt.Errorf("parse estimate_run created_at: %w", err)
	}
	r.CreatedAt = t
	return cloneEstimateRun(r), nil
}

func scanSimulationRun(row rowScanner) (SimulationRun, error) {
	var r SimulationRun
	var cfgJSON, metricsJSON, artifactsJSON, createdRaw string
	if err := row.Scan(
		&r.ID,
		&r.DeploymentID,
		&r.ClusterID,
		&r.Namespace,
		&r.Status,
		&r.RunnerPodName,
		&cfgJSON,
		&metricsJSON,
		&artifactsJSON,
		&r.FailureDetail,
		&r.StartedAt,
		&r.FinishedAt,
		&createdRaw,
	); err != nil {
		return SimulationRun{}, err
	}
	if strings.TrimSpace(cfgJSON) != "" {
		if err := json.Unmarshal([]byte(cfgJSON), &r.Config); err != nil {
			return SimulationRun{}, fmt.Errorf("unmarshal simulation config_json: %w", err)
		}
	}
	if trimmed := strings.TrimSpace(metricsJSON); trimmed != "" && trimmed != "{}" && trimmed != "null" {
		var m ClientMetrics
		if err := json.Unmarshal([]byte(trimmed), &m); err != nil {
			return SimulationRun{}, fmt.Errorf("unmarshal simulation client_metrics_json: %w", err)
		}
		r.ClientMetrics = &m
	}
	if strings.TrimSpace(artifactsJSON) != "" {
		if err := json.Unmarshal([]byte(artifactsJSON), &r.Artifacts); err != nil {
			return SimulationRun{}, fmt.Errorf("unmarshal simulation artifacts_json: %w", err)
		}
	}
	t, err := time.Parse(time.RFC3339Nano, createdRaw)
	if err != nil {
		return SimulationRun{}, fmt.Errorf("parse simulation created_at: %w", err)
	}
	r.CreatedAt = t
	return cloneSimulationRun(r), nil
}

func scanAPIToken(row rowScanner) (APIToken, error) {
	var tok APIToken
	var expiresRaw, lastUsedRaw, revokedRaw, createdRaw string
	if err := row.Scan(
		&tok.ID,
		&tok.Name,
		&tok.Prefix,
		&tok.SecretHash,
		&expiresRaw,
		&lastUsedRaw,
		&revokedRaw,
		&createdRaw,
	); err != nil {
		return APIToken{}, err
	}
	var err error
	if tok.ExpiresAt, err = parseOptionalTime(expiresRaw, "api_tokens.expires_at"); err != nil {
		return APIToken{}, err
	}
	if tok.LastUsedAt, err = parseOptionalTime(lastUsedRaw, "api_tokens.last_used_at"); err != nil {
		return APIToken{}, err
	}
	if tok.RevokedAt, err = parseOptionalTime(revokedRaw, "api_tokens.revoked_at"); err != nil {
		return APIToken{}, err
	}
	createdAt, err := time.Parse(time.RFC3339Nano, createdRaw)
	if err != nil {
		return APIToken{}, fmt.Errorf("parse api_tokens.created_at: %w", err)
	}
	tok.CreatedAt = createdAt
	return cloneAPIToken(tok), nil
}

func scanModelCatalogEntry(row rowScanner) (ModelCatalogEntry, error) {
	var e ModelCatalogEntry
	var inputJSON, outputJSON, createdRaw, updatedRaw string
	if err := row.Scan(
		&e.ID,
		&e.Name,
		&e.RepoID,
		&e.Publisher,
		&e.Task,
		&e.Dtype,
		&e.WeightGiB,
		&e.ContextLength,
		&e.MaxOutputTokens,
		&e.ParametersB,
		&inputJSON,
		&outputJSON,
		&e.DefaultEngine,
		&e.DefaultPreset,
		&createdRaw,
		&updatedRaw,
	); err != nil {
		return ModelCatalogEntry{}, err
	}
	if strings.TrimSpace(inputJSON) != "" {
		if err := json.Unmarshal([]byte(inputJSON), &e.InputTypes); err != nil {
			return ModelCatalogEntry{}, fmt.Errorf("unmarshal model_catalog_entries.input_types_json: %w", err)
		}
	}
	if strings.TrimSpace(outputJSON) != "" {
		if err := json.Unmarshal([]byte(outputJSON), &e.OutputTypes); err != nil {
			return ModelCatalogEntry{}, fmt.Errorf("unmarshal model_catalog_entries.output_types_json: %w", err)
		}
	}
	createdAt, err := time.Parse(time.RFC3339Nano, createdRaw)
	if err != nil {
		return ModelCatalogEntry{}, fmt.Errorf("parse model_catalog_entries.created_at: %w", err)
	}
	updatedAt, err := time.Parse(time.RFC3339Nano, updatedRaw)
	if err != nil {
		return ModelCatalogEntry{}, fmt.Errorf("parse model_catalog_entries.updated_at: %w", err)
	}
	e.CreatedAt = createdAt
	e.UpdatedAt = updatedAt
	return cloneModelCatalogEntry(e), nil
}

func formatOptionalTime(t *time.Time) string {
	if t == nil || t.IsZero() {
		return ""
	}
	return t.UTC().Format(time.RFC3339Nano)
}

func parseOptionalTime(raw, field string) (*time.Time, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return nil, nil
	}
	parsed, err := time.Parse(time.RFC3339Nano, trimmed)
	if err != nil {
		return nil, fmt.Errorf("parse %s: %w", field, err)
	}
	utc := parsed.UTC()
	return &utc, nil
}

func boolToInt(b bool) int {
	if b {
		return 1
	}
	return 0
}
