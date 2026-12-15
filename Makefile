.PHONY: build test race vet cross-check format lint mlx-check openvino-check

GO ?= go
GOLANGCI_LINT ?= golangci-lint
BIN_DIR ?= bin

HOST_OS := $(shell uname -s)
ifeq ($(HOST_OS),Darwin)
HOST_CGO := 1
else
HOST_CGO := 0
endif

build:
	@mkdir -p $(BIN_DIR)
	CGO_ENABLED=$(HOST_CGO) $(GO) build -trimpath -o $(BIN_DIR)/parasail ./cmd/parasail

test:
	CGO_ENABLED=$(HOST_CGO) $(GO) test ./...

race:
	$(GO) test -race ./...

vet:
	CGO_ENABLED=$(HOST_CGO) $(GO) vet ./...

format:
	find . -name '*.go' -not -path './.git/*' -exec gofmt -w -s {} +

lint:
	CGO_ENABLED=$(HOST_CGO) $(GO) vet ./...
	$(GOLANGCI_LINT) run ./...

mlx-check:
	cd sidecars/mlx && uv run ruff check . && uv run ruff format --check . && uv run pytest -q

openvino-check:
	cd sidecars/openvino_onnx && uv run ruff check . && uv run ruff format --check . && uv run pytest -q

# darwin needs CGO for screenshot's CoreGraphics capture, so the darwin
# target must be built on a macOS host with a C compiler; the windows and
# linux targets are built with CGO_ENABLED=0.
cross-check:
	@mkdir -p $(BIN_DIR)
	CGO_ENABLED=1 GOOS=darwin GOARCH=arm64 $(GO) build -trimpath -o $(BIN_DIR)/parasail-darwin-arm64 ./cmd/parasail
	CGO_ENABLED=0 GOOS=windows GOARCH=amd64 $(GO) build -trimpath -o $(BIN_DIR)/parasail-windows-amd64.exe ./cmd/parasail
	CGO_ENABLED=0 GOOS=linux GOARCH=amd64 $(GO) build -trimpath -o $(BIN_DIR)/parasail-linux-amd64 ./cmd/parasail
