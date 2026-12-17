package ledger

import (
	"encoding/json"
	"errors"
	"time"

	"thinkscale/internal/scheduler"
)

var (
	ErrInvalid      = errors.New("invalid request")
	ErrNotFound     = errors.New("not found")
	ErrConflict     = errors.New("conflict")
	ErrInsufficient = errors.New("insufficient available tokens")
	ErrStaleLease   = errors.New("stale or expired worker lease")
	ErrBackendUsage = errors.New("backend usage violates the prepared token bound")
)

const (
	Reserved     = "reserved"
	Conservative = "conservative"
	Confirmed    = "confirmed"
	Released     = "released"
)

type BatchSpec struct {
	ID              string     `json:"id"`
	Policy          string     `json:"policy"`
	TokenCap        int64      `json:"token_cap"`
	Tasks           []TaskSpec `json:"tasks"`
	Workload        string     `json:"workload,omitempty"`
	Model           string     `json:"model,omitempty"`
	Backend         string     `json:"backend,omitempty"`
	GenerationLimit int64      `json:"generation_limit,omitempty"`
	MaxAttempts     int64      `json:"max_attempts,omitempty"`
	InferenceSlots  int64      `json:"inference_slots,omitempty"`
}

type TaskSpec struct {
	ID    string          `json:"id"`
	Input json.RawMessage `json:"input"`
}

type Reservation struct {
	ID              string          `json:"id"`
	TaskID          string          `json:"task_id"`
	Request         json.RawMessage `json:"request"`
	InputTokens     int64           `json:"input_tokens"`
	GenerationLimit int64           `json:"generation_limit"`
}

type Settlement struct {
	State       string `json:"state"`
	UsageTokens *int64 `json:"usage_tokens,omitempty"`
}

type Balance struct {
	TokenCap           int64 `json:"token_cap"`
	ReservedTokens     int64 `json:"reserved_tokens"`
	ConfirmedTokens    int64 `json:"confirmed_tokens"`
	ConservativeTokens int64 `json:"conservative_tokens"`
	AvailableTokens    int64 `json:"available_tokens"`
}

func (b *Balance) updateAvailable() {
	b.AvailableTokens = b.TokenCap - b.ConfirmedTokens - b.ConservativeTokens - b.ReservedTokens
}

type Snapshot struct {
	ID              string              `json:"id"`
	Policy          string              `json:"policy"`
	State           string              `json:"state"`
	Workload        string              `json:"workload,omitempty"`
	Model           string              `json:"model,omitempty"`
	Backend         string              `json:"backend,omitempty"`
	GenerationLimit int64               `json:"generation_limit,omitempty"`
	MaxAttempts     int64               `json:"max_attempts,omitempty"`
	InferenceSlots  int64               `json:"inference_slots,omitempty"`
	PolicyVersion   string              `json:"policy_version,omitempty"`
	Scheduler       *scheduler.Artifact `json:"-"`
	TraceID         string              `json:"trace_id,omitempty"`
	traceParent     string
	traceState      string
	Balance
	Tasks    []Task    `json:"tasks"`
	Attempts []Attempt `json:"attempts"`
	Jobs     []Job     `json:"jobs"`
	Events   []Event   `json:"events"`
}

type Task struct {
	ID               string          `json:"id" db:"id"`
	Input            json.RawMessage `json:"input" db:"input"`
	State            string          `json:"state" db:"state"`
	CurrentAttemptID *string         `json:"current_attempt_id" db:"current_attempt_id"`
	Outcome          *string         `json:"outcome" db:"outcome"`
}

type Attempt struct {
	Reservation
	TokenBound             int64   `json:"token_bound"`
	AccountingState        string  `json:"accounting_state"`
	UsageTokens            *int64  `json:"usage_tokens"`
	Candidate              *string `json:"candidate,omitempty"`
	Outcome                *string `json:"outcome,omitempty"`
	BackendInputTokens     *int64  `json:"backend_input_tokens,omitempty"`
	BackendGeneratedTokens *int64  `json:"backend_generated_tokens,omitempty"`
	AccountingFault        bool    `json:"accounting_fault"`
}

type Job struct {
	ID              int64   `json:"id" db:"id"`
	TaskID          string  `json:"task_id" db:"task_id"`
	AttemptID       *string `json:"attempt_id" db:"attempt_id"`
	AttemptNumber   int64   `json:"attempt_number" db:"attempt_number"`
	LeaseGeneration int64   `json:"lease_generation" db:"lease_generation"`
	Kind            string  `json:"kind" db:"kind"`
	State           string  `json:"state" db:"state"`
}

type Event struct {
	ID        int64           `json:"id" db:"id"`
	AttemptID *string         `json:"attempt_id" db:"attempt_id"`
	Kind      string          `json:"kind" db:"kind"`
	Tokens    int64           `json:"tokens" db:"tokens"`
	CreatedAt time.Time       `json:"created_at" db:"created_at"`
	Details   json.RawMessage `json:"details,omitempty" db:"details"`
}
