package mlxrunner

import (
	"context"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
)

// aheadTestDraft is the real DFlash2 draft as the scheduler uses it, without
// ForwardAhead.
type aheadTestDraft interface {
	model.BlockSelector
	dflashBatchModel
	dflashBatchSelector
}

// aheadCountingDraft exposes the real draft's ForwardAhead and counts
// proposals drafted ahead and adopted.
type aheadCountingDraft struct {
	aheadTestDraft
	ahead              dflashAheadModel
	drafted, adoptions int
}

func (d *aheadCountingDraft) ForwardAhead(b *batch.Batch, count *mlx.Array, caches []cache.Layer) (*mlx.Array, []*mlx.Array, []*mlx.Array) {
	d.drafted++
	return d.ahead.ForwardAhead(b, count, caches)
}

func (d *aheadCountingDraft) CommitContext(offset, rows int, keys, values []*mlx.Array, caches []cache.Layer) {
	d.adoptions++
	d.ahead.CommitContext(offset, rows, keys, values, caches)
}

// aheadHiddenDraft hides ForwardAhead, so every round drafts the usual way.
type aheadHiddenDraft struct{ aheadTestDraft }

func aheadRequest(t *testing.T, r *Runner, prompt string, count int, temperature float32) request {
	t.Helper()
	request := rippleRunnerRequest(t, r, prompt, count)
	request.SamplerOpts.Logprobs, request.SamplerOpts.TopLogprobs = false, 0
	request.SamplerOpts.Temperature = temperature
	if temperature > 0 {
		request.SamplerOpts.TopK = 5
	}
	request.Ctx = t.Context()
	return request
}

func aheadText(t *testing.T, request request, count int) string {
	t.Helper()
	var text strings.Builder
	for response := range request.Responses {
		if response.Error != nil {
			t.Fatal(*response.Error)
		}
		text.WriteString(response.Content)
	}
	if text.Len() != count {
		t.Fatalf("generated %q, want %d tokens", text.String(), count)
	}
	return text.String()
}

func runAheadRequest(t *testing.T, r *Runner, prompt string, count int, temperature float32) string {
	t.Helper()
	request := aheadRequest(t, r, prompt, count, temperature)
	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Minute)
	defer cancel()
	request.Ctx = ctx
	if err := runRippleScheduledRequest(r, request); err != nil {
		t.Fatal(err)
	}
	return aheadText(t, request, count)
}

// runStaggeredAheadRequests starts one request alone and admits a second once
// the first has generated join tokens, then steps both to completion.
func runStaggeredAheadRequests(t *testing.T, r *Runner, join int, temperature float32) (string, string) {
	t.Helper()
	const countA, countB = 40, 20
	a := aheadRequest(t, r, "abcdefghi", countA, temperature)
	b := aheadRequest(t, r, "cbacbacba", countB, temperature)
	s := &batchScheduler{r: r, slots: make([]*batchSlot, 2)}
	joined, done := false, false
	for !done {
		if err := r.onMLX(t.Context(), func() error {
			mlx.Scoped(func() {
				if s.slots[0] == nil {
					s.admitGeneration(a, 0)
				} else if out := s.slots[0].request.output; !joined && out != nil && out.generated >= join {
					s.admitGeneration(b, 1)
					joined = true
				}
				s.step()
				if done = joined && s.slots[0].request == nil && s.slots[1].request == nil; done {
					for _, slot := range s.slots {
						slot.cache.close()
					}
				}
			})
			return nil
		}); err != nil {
			t.Fatal(err)
		}
	}
	return aheadText(t, a, countA), aheadText(t, b, countB)
}

func liveArrays(t *testing.T) (live int) {
	t.Helper()
	mlxtest.Run(t, func(t *mlxtest.T) { live = mlx.LiveArrays() })
	return live
}

// A proposal drafted behind the verification changes nothing the request
// sees: greedy and seeded outputs match drafting after it, budget tails
// included, and the runner holds no more arrays afterwards.
func TestDFlashAheadMatchesDraftingAfter(t *testing.T) {
	name := writeRippleDFlash2RunnerModel(t)
	for _, cut := range []bool{false, true} {
		for _, temperature := range []float32{0, 0.9} {
			t.Run(fmt.Sprintf("cut=%v/temperature=%v", cut, temperature), func(t *testing.T) {
				ahead := loadRippleRunner(t, name)
				counter := &aheadCountingDraft{aheadTestDraft: ahead.spec.draft.(aheadTestDraft), ahead: ahead.spec.draft.(dflashAheadModel)}
				ahead.spec.draft, ahead.spec.confidenceCut = counter, cut
				after := loadRippleRunner(t, name)
				after.spec.draft, after.spec.confidenceCut = &aheadHiddenDraft{after.spec.draft.(aheadTestDraft)}, cut

				for _, prompt := range []string{"abcdefghi", "cbacbacba"} {
					for _, count := range []int{3, 12, 40} {
						if got, want := runAheadRequest(t, ahead, prompt, count, temperature), runAheadRequest(t, after, prompt, count, temperature); got != want {
							t.Errorf("prompt %q budget %d: drafted ahead %q, drafted after %q", prompt, count, got, want)
						}
					}
				}
				if counter.drafted == 0 || counter.adoptions != counter.drafted {
					t.Fatalf("drafted ahead %d, adopted %d", counter.drafted, counter.adoptions)
				}

				// The first repeats settle the prefix cache's entries.
				runAheadRequest(t, ahead, "abcdefghi", 40, temperature)
				runAheadRequest(t, ahead, "abcdefghi", 40, temperature)
				live := liveArrays(t)
				runAheadRequest(t, ahead, "abcdefghi", 40, temperature)
				if got := liveArrays(t); got != live {
					t.Fatalf("live arrays %d after a repeated request, want %d", got, live)
				}
			})
		}
	}
}

// A request that joins a lone one makes the next tick draft both together,
// dropping the block drafted ahead; its draws must not move either seeded
// stream.
func TestDFlashAheadDroppedWhenPeerJoins(t *testing.T) {
	name := writeRippleDFlash2RunnerModel(t)
	for _, temperature := range []float32{0, 0.9} {
		t.Run(fmt.Sprintf("temperature=%v", temperature), func(t *testing.T) {
			ahead := loadRippleRunner(t, name)
			counter := &aheadCountingDraft{aheadTestDraft: ahead.spec.draft.(aheadTestDraft), ahead: ahead.spec.draft.(dflashAheadModel)}
			ahead.spec.draft = counter
			after := loadRippleRunner(t, name)
			after.spec.draft = &aheadHiddenDraft{after.spec.draft.(aheadTestDraft)}

			for _, join := range []int{5, 12} {
				gotA, gotB := runStaggeredAheadRequests(t, ahead, join, temperature)
				wantA, wantB := runStaggeredAheadRequests(t, after, join, temperature)
				if gotA != wantA || gotB != wantB {
					t.Errorf("join at %d: drafted ahead %q, %q; drafted after %q, %q", join, gotA, gotB, wantA, wantB)
				}
			}
			if counter.adoptions >= counter.drafted {
				t.Fatalf("drafted ahead %d, adopted %d: no proposal was dropped", counter.drafted, counter.adoptions)
			}
		})
	}
}
