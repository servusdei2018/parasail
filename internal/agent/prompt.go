package agent

import (
	"fmt"
	"image"
	"strings"

	"github.com/servusdei2018/parasail/internal/infer"
)

// Observation describes the latest capture for one planner turn.
type Observation struct {
	// Changed reports whether the captured frame differs from the
	// previously observed frame.
	Changed bool
	// ChangeRatio is the fraction of tiles that changed.
	ChangeRatio float64
	// Note is an optional short note, such as an unchanged screen.
	Note string
}

// historyParams carries the fields used to build one history entry.
type historyParams struct {
	Step            int
	Summary         string
	Target          string
	Point           image.Point
	HasPoint        bool
	VisibilityProb  *float64
	DestructiveProb *float64
	FoundProb       *float64
	Outcome         string
}

// systemPromptText instructs the planner to emit one JSON action.
const systemPromptText = `You control a computer from a text description of the task and recent steps.
Reply with exactly one JSON action object and nothing else. No prose, no markdown, no extra fields.

Actions and fields:
- {"action":"click","target":"<thing to click in words>","button":"left|right|middle","double":false}
  button defaults to left and double defaults to false when omitted.
- {"action":"type","text":"<text to type>","target":"<optional element to focus first>","submit":false}
  text is required and may be empty. submit defaults to false; when true, Enter is sent after typing.
- {"action":"hotkey","keys":["ctrl","s"]}
  keys needs at least one key. Use simple lowercase names: "ctrl","shift","alt","enter","esc","tab","a","s".
- {"action":"scroll","dx":0,"dy":-3,"target":"<optional element to move to first>"}
  dx and dy are integer detents, not both zero.
- {"action":"wait","seconds":2}
  seconds is a number with 0 < seconds <= 60.
- {"action":"done","summary":"<short summary>"}
  summary is optional.
- {"action":"ask_user","question":"<question>"}
  question is required and non-empty.

Rules:
- Targets are descriptions in words, such as "the blue Export button". Never emit coordinates.
- Do only one action per reply. The host grounds targets, checks the screen, and acts.
- Verify on screen that the goal is complete before using done.
- Use ask_user when the request is ambiguous or the next step may destroy data.
- If a recent step failed or a target was not visible, pick a different next step.
`

// SystemPrompt returns the planner system prompt.
func SystemPrompt() string {
	return systemPromptText
}

// BuildUserTurn formats one user turn for the planner.
func BuildUserTurn(goal string, step, maxSteps int, observation Observation, history []string) string {
	var builder strings.Builder
	fmt.Fprintf(&builder, "Goal: %s\n", goal)
	fmt.Fprintf(&builder, "Step: %d/%d\n", step, maxSteps)
	fmt.Fprintf(&builder, "Screen changed: %t (change_ratio=%.2f)\n", observation.Changed, observation.ChangeRatio)
	if observation.Note != "" {
		fmt.Fprintf(&builder, "Note: %s\n", observation.Note)
	}
	builder.WriteString("History:\n")
	start := 0
	if len(history) > 8 {
		start = len(history) - 8
	}
	if start == len(history) {
		builder.WriteString("- none\n")
	} else {
		for _, entry := range history[start:] {
			builder.WriteString("- " + entry + "\n")
		}
	}
	builder.WriteString("Reply with exactly one JSON action object.")
	return builder.String()
}

// actionSummary returns a compact one-line description of an action.
func actionSummary(action *infer.Action) string {
	if action == nil {
		return "unknown"
	}
	switch action.Action {
	case infer.ActionClick:
		return clickSummary(action)
	case infer.ActionType:
		return typeSummary(action)
	case infer.ActionHotkey:
		return "hotkey " + strings.Join(action.Keys, "+")
	case infer.ActionScroll:
		summary := fmt.Sprintf("scroll dx=%d dy=%d", intValue(action.DX), intValue(action.DY))
		if action.HasTarget() {
			summary += fmt.Sprintf(" at '%s'", *action.Target)
		}
		return summary
	case infer.ActionWait:
		return fmt.Sprintf("wait %gs", floatValue(action.Seconds))
	case infer.ActionDone:
		if summary := stringValue(action.Summary); summary != "" {
			return "done: " + summary
		}
		return "done"
	case infer.ActionAskUser:
		return "ask_user: " + stringValue(action.Question)
	default:
		return action.Action
	}
}

// clickSummary describes a click action.
func clickSummary(action *infer.Action) string {
	summary := fmt.Sprintf("click '%s'", stringValue(action.Target))
	if action.Button != nil && *action.Button != "left" {
		summary += " " + *action.Button
	}
	if action.EffectiveDouble() {
		summary += " double"
	}
	return summary
}

// typeSummary describes a type action.
func typeSummary(action *infer.Action) string {
	summary := fmt.Sprintf("type %q", truncateRunes(stringValue(action.Text), 80))
	if action.HasTarget() {
		summary += fmt.Sprintf(" into '%s'", *action.Target)
	}
	if action.EffectiveSubmit() {
		summary += " submit"
	}
	return summary
}

// actedHistory builds a history entry for an acted step.
func actedHistory(params historyParams) string {
	entry := fmt.Sprintf("step %d: %s", params.Step, params.Summary)
	if params.HasPoint {
		entry += fmt.Sprintf(" at (%d, %d)", params.Point.X, params.Point.Y)
	}
	if params.VisibilityProb != nil {
		entry += fmt.Sprintf(" vis=%.2f", *params.VisibilityProb)
	}
	if params.DestructiveProb != nil {
		entry += fmt.Sprintf(" destructive=%.2f", *params.DestructiveProb)
	}
	outcome := params.Outcome
	if outcome == "" {
		outcome = "acted"
	}
	return entry + " " + outcome
}

// notVisibleHistory builds a history entry for a target that was not seen.
func notVisibleHistory(params historyParams) string {
	entry := actedHistory(historyParams{
		Step:            params.Step,
		Summary:         params.Summary,
		Point:           params.Point,
		HasPoint:        params.HasPoint,
		VisibilityProb:  params.VisibilityProb,
		DestructiveProb: params.DestructiveProb,
	})
	entry = strings.TrimSuffix(entry, " acted") + " not visible"
	if params.FoundProb != nil {
		entry += fmt.Sprintf(" found_prob=%.2f", *params.FoundProb)
	}
	return entry
}

// askHistory builds a history entry for an ask_user step.
func askHistory(step int, question, answer string) string {
	return fmt.Sprintf("step %d: asked: %s answer: %s", step, question, answer)
}

// truncateRunes shortens text to at most limit runes.
func truncateRunes(text string, limit int) string {
	runes := []rune(text)
	if len(runes) <= limit {
		return text
	}
	return string(runes[:limit]) + "..."
}

// stringValue dereferences a string pointer, returning empty for nil.
func stringValue(value *string) string {
	if value == nil {
		return ""
	}
	return *value
}

// intValue dereferences an int pointer, returning zero for nil.
func intValue(value *int) int {
	if value == nil {
		return 0
	}
	return *value
}

// floatValue dereferences a float pointer, returning zero for nil.
func floatValue(value *float64) float64 {
	if value == nil {
		return 0
	}
	return *value
}
