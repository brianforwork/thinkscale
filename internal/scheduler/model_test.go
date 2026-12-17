package scheduler

import (
	"math"
	"testing"
)

func TestLinearPredictionsUseOnlyPreparedFeatures(t *testing.T) {
	artifact := Artifact{
		GenerationLimit: 8, MaxAttempts: 4,
		Prior: map[string]Estimate{
			"pooled":      {PassProbability: 0.6, GeneratedTokens: 5},
			"2":           {PassProbability: 0.3, GeneratedTokens: 6},
			"2:incorrect": {PassProbability: 0.4, GeneratedTokens: 7},
		},
		Success: Linear{Intercept: -1, Weights: []float64{3, 4, 2, 0}},
		Cost:    Linear{Intercept: 8, Weights: []float64{0, 0, -1, 2}},
	}
	both := artifact.Rank("learned", 2, 4, "incorrect")
	if want := 1 / (1 + math.Exp(-4)); math.Abs(*both.PassProbability-want) > 1e-12 ||
		both.ExpectedTokens != 11 || math.Abs(both.Score-want/11) > 1e-12 {
		t.Fatalf("unexpected predictions: %+v", both)
	}
	onlyCost := artifact.Rank("learned_cost", 2, 4, "incorrect")
	if *onlyCost.PassProbability != 0.4 || onlyCost.ExpectedTokens != 11 {
		t.Fatalf("cost ablation replaced the heuristic probability: %+v", onlyCost)
	}
	fallback := artifact.Rank("learned", 2, 4, "inference_lost")
	if *fallback.PassProbability != 0.3 || fallback.ExpectedTokens != 10 {
		t.Fatalf("unseen recovery state did not fall back to attempt priors: %+v", fallback)
	}
}
