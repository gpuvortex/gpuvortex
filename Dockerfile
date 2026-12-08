# Stage 1: Build the React/TypeScript admin UI
FROM node:22-alpine AS web-build
WORKDIR /src/web
COPY web/package.json web/package-lock.json* ./
RUN if [ -f package-lock.json ]; then npm ci; else npm install; fi
COPY web/ ./
RUN npm run build

# Stage 2: Build the static Go control-plane binary
FROM golang:1.23-alpine AS api-build
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY cmd ./cmd
COPY internal ./internal
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /out/gpuvortex ./cmd/gpuvortex

# Stage 3: Minimal runtime container
FROM alpine:3.21
RUN apk add --no-cache ca-certificates tzdata \
 && adduser -D -u 65532 -g gpuvortex gpuvortex \
 && mkdir -p /var/lib/gpuvortex /srv/web \
 && chown -R 65532:65532 /var/lib/gpuvortex /srv/web

WORKDIR /app
COPY LICENSE ./LICENSE
COPY --from=api-build /out/gpuvortex /usr/local/bin/gpuvortex
COPY --from=web-build /src/web/dist /srv/web

ENV GPUVORTEX_ADDR=:8080
ENV GPUVORTEX_STATIC_DIR=/srv/web
VOLUME ["/var/lib/gpuvortex"]
EXPOSE 8080
USER 65532:65532

ENTRYPOINT ["/usr/local/bin/gpuvortex"]
