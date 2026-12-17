package scheduler

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"math"
	"os"
	"slices"
	"strconv"
)

const RoundRobin = "round_robin"

var features = []string{"attempt_fraction", "prompt_to_generation_limit", "previous_incorrect", "previous_unparseable"}

type Estimate struct {
	PassProbability float64 `json:"pass_probability"`
	GeneratedTokens float64 `json:"generated_tokens"`
}

type Linear struct {
	Intercept float64   `json:"intercept"`
	Weights   []float64 `json:"weights"`
}

type Counts struct {
	GeneratedTokens int64 `json:"generated_tokens"`
	Observations    int64 `json:"observations"`
}

type Artifact struct {
	SchemaVersion   int                 `json:"schema_version"`
	Workload        string              `json:"workload"`
	Model           string              `json:"model"`
	GenerationLimit int64               `json:"generation_limit"`
	MaxAttempts     int64               `json:"max_attempts"`
	Features        []string            `json:"features"`
	Prior           map[string]Estimate `json:"prior"`
	CheapestFirst   struct {
		ByAttempt map[string]Counts `json:"by_attempt"`
		Pooled    Counts            `json:"pooled"`
	} `json:"cheapest_first"`
	Success Linear `json:"success"`
	Cost    Linear `json:"cost"`
}

func Load(path string) (*Artifact, string, error) {
	if path == "" {
		return nil, "", nil
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, "", err
	}
	var artifact Artifact
	if err := json.Unmarshal(raw, &artifact); err != nil {
		return nil, "", err
	}
	if !artifact.valid() {
		return nil, "", errors.New("invalid scheduler artifact")
	}
	hash := sha256.Sum256(raw)
	return &artifact, hex.EncodeToString(hash[:]), nil
}

func (a *Artifact) valid() bool {
	if a.SchemaVersion != 1 || !slices.Equal(a.Features, features) || a.Model == "" || a.Workload == "" ||
		a.GenerationLimit <= 0 || a.MaxAttempts < 1 || a.CheapestFirst.Pooled.Observations <= 0 ||
		a.CheapestFirst.Pooled.GeneratedTokens <= 0 {
		return false
	}
	if _, ok := a.Prior["pooled"]; !ok {
		return false
	}
	for _, estimate := range a.Prior {
		if estimate.PassProbability < 0 || estimate.PassProbability > 1 ||
			estimate.GeneratedTokens < 1 || estimate.GeneratedTokens > float64(a.GenerationLimit) {
			return false
		}
	}
	for _, counts := range a.CheapestFirst.ByAttempt {
		if counts.Observations <= 0 || counts.GeneratedTokens <= 0 {
			return false
		}
	}
	return len(a.Success.Weights) == len(features) && len(a.Cost.Weights) == len(features)
}

func (a *Artifact) Supports(workload, model string, limit, maxAttempts int64) bool {
	return a != nil && workload == a.Workload && model == a.Model && limit == a.GenerationLimit && maxAttempts <= a.MaxAttempts
}

func Known(policy string) bool {
	switch policy {
	case RoundRobin, "cheapest_first", "attempt_aware", "heuristic", "learned_success", "learned_cost", "learned":
		return true
	default:
		return false
	}
}

type Decision struct {
	ExpectedTokens  float64  `json:"expected_tokens"`
	PassProbability *float64 `json:"pass_probability,omitempty"`
	Score           float64  `json:"score"`
}

func (a *Artifact) Rank(policy string, number, inputTokens int64, previous string) Decision {
	group := strconv.FormatInt(number, 10)
	if policy == "cheapest_first" {
		counts, ok := a.CheapestFirst.ByAttempt[group]
		if !ok {
			counts = a.CheapestFirst.Pooled
		}
		cost := float64(inputTokens) + float64(counts.GeneratedTokens)/float64(counts.Observations)
		return Decision{ExpectedTokens: cost, Score: 1 / cost}
	}
	estimate, ok := a.Prior[group]
	if !ok {
		estimate = a.Prior["pooled"]
	}
	if previous == "" {
		previous = "no_prior_attempt"
	}
	if policy != "attempt_aware" {
		if subgroup, ok := a.Prior[group+":"+previous]; ok {
			estimate = subgroup
		}
		switch previous {
		case "no_prior_attempt", "incorrect", "unparseable":
			vector := []float64{
				float64(number-1) / float64(max(1, a.MaxAttempts-1)),
				float64(inputTokens) / float64(a.GenerationLimit),
				binary(previous == "incorrect"),
				binary(previous == "unparseable"),
			}
			if policy == "learned" || policy == "learned_success" {
				logit := min(50, max(-50, a.Success.predict(vector)))
				estimate.PassProbability = 1 / (1 + math.Exp(-logit))
			}
			if policy == "learned" || policy == "learned_cost" {
				estimate.GeneratedTokens = max(1, min(float64(a.GenerationLimit), a.Cost.predict(vector)))
			}
		}
	}
	cost := float64(inputTokens) + estimate.GeneratedTokens
	return Decision{ExpectedTokens: cost, PassProbability: &estimate.PassProbability, Score: estimate.PassProbability / cost}
}

func (m Linear) predict(vector []float64) float64 {
	var value float64
	for i, weight := range m.Weights {
		value += weight * vector[i]
	}
	return m.Intercept + value
}

func binary(value bool) float64 {
	if value {
		return 1
	}
	return 0
}
