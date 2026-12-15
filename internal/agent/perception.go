package agent

import (
	"context"
	"fmt"

	"github.com/servusdei2018/parasail/internal/infer"
)

// SystemOneDecider adapts a SystemOneClient to the Decider interface.
type SystemOneDecider struct {
	client *infer.SystemOneClient
}

// NewSystemOneDecider returns a SystemOneDecider backed by client.
func NewSystemOneDecider(client *infer.SystemOneClient) *SystemOneDecider {
	return &SystemOneDecider{client: client}
}

var _ Decider = (*SystemOneDecider)(nil)

// Nouls asks every question in one batched noul query and returns the
// probabilities in request order.
func (d *SystemOneDecider) Nouls(ctx context.Context, img infer.Image, questions []string) ([]float64, error) {
	if len(questions) == 0 {
		return make([]float64, 0), nil
	}
	if d == nil || d.client == nil {
		return nil, fmt.Errorf("%w: systemone client", ErrNilDependency)
	}
	queries := make([]infer.Query, 0, len(questions))
	for index := range questions {
		id := fmt.Sprintf("n%d", index)
		queries = append(queries, infer.NoulQuery(id, questions[index], "", ""))
	}
	resp, err := d.client.Query(ctx, img, queries)
	if err != nil {
		return nil, err
	}
	probs := make([]float64, 0, len(questions))
	for index := range questions {
		id := fmt.Sprintf("n%d", index)
		result, ok := resp.Results[id]
		if !ok {
			return nil, fmt.Errorf("%w: missing result for query %q", infer.ErrInvalidResponse, id)
		}
		if result.Kind != infer.KindNoul {
			return nil, fmt.Errorf("%w: result kind %q for query %q", infer.ErrInvalidResponse, result.Kind, id)
		}
		if result.Prob == nil {
			return nil, fmt.Errorf("%w: missing prob for query %q", infer.ErrInvalidResponse, id)
		}
		probs = append(probs, *result.Prob)
	}
	return probs, nil
}
