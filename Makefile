SHELL := /bin/bash

# ── Paths ─────────────────────────────────────────────────────────────────────
BINARY      := go-wakeword
MODULE      := .
REFS_DIR    := refs
RECORDINGS  := recordings

# ── Default target ─────────────────────────────────────────────────────────────
.DEFAULT_GOAL := help

# ── Go ─────────────────────────────────────────────────────────────────────────
.PHONY: build
build: ## Compile the wake-word detector into the project root
	go build -o $(BINARY) $(MODULE)
	@echo "✓ binary: ./$(BINARY)"

.PHONY: vet
vet: ## Run go vet
	go vet $(MODULE)

.PHONY: test
test: ## Run the test suite with the race detector
	go test $(MODULE) -race -count=1

.PHONY: fmt
fmt: ## Format the Go sources
	gofmt -w main.go
	@echo "✓ formatted"

.PHONY: fmt-check
fmt-check: ## Fail if any source is not gofmt-clean
	@unformatted=$$(gofmt -l main.go); \
	if [ -n "$$unformatted" ]; then \
		echo "✗ not gofmt-clean: $$unformatted"; \
		exit 1; \
	fi; \
	echo "✓ gofmt-clean"

.PHONY: check
check: fmt-check vet build ## fmt-check + vet + build (what CI runs)

# ── Run ────────────────────────────────────────────────────────────────────────
.PHONY: run
run: build ## Build and run with ./refs and ./recordings
	@if [ ! -d $(REFS_DIR) ] || [ -z "$$(ls -A $(REFS_DIR) 2>/dev/null)" ]; then \
		echo "ERROR: no reference recordings in ./$(REFS_DIR)."; \
		echo "Record 3-4 samples of your wake phrase with:"; \
		echo "  arecord -r 16000 -c 1 -f S16_LE -d 1.5 $(REFS_DIR)/sample-1.wav"; \
		exit 1; \
	fi
	./$(BINARY)

# ── Clean ──────────────────────────────────────────────────────────────────────
.PHONY: clean
clean: ## Remove the compiled binary
	rm -f $(BINARY)

.PHONY: clean-recordings
clean-recordings: ## Delete saved wake-word recordings (NOT the references)
	rm -f $(RECORDINGS)/*.wav

# ── Help ───────────────────────────────────────────────────────────────────────
.PHONY: help
help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'