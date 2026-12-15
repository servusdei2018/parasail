package infer

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/servusdei2018/parasail/internal/capture"
)

// grounderRecorder captures systemone requests made by a Grounder.
type grounderRecorder struct {
	mu                 sync.Mutex
	boxCalls           int
	choiceCalls        int
	choiceCriteria     [][]string
	choiceDims         []image.Point
	choiceInstructions []string
	boxInstructions    []string
}

func (rec *grounderRecorder) snapshot() (boxCalls, choiceCalls int) {
	rec.mu.Lock()
	defer rec.mu.Unlock()
	return rec.boxCalls, rec.choiceCalls
}

type grounderWireRequest struct {
	Image struct {
		MediaType string `json:"media_type"`
		Data      string `json:"data"`
	} `json:"image"`
	Queries []struct {
		ID           string          `json:"id"`
		Kind         string          `json:"kind"`
		Instructions string          `json:"instructions"`
		Criteria     json.RawMessage `json:"criteria"`
	} `json:"queries"`
}

// newGrounderServer builds a scripted systemone server. boxStatus
// and boxBody answer box queries; pick answers choice queries by
// 1-based call number with a criteria index and label.
func newGrounderServer(
	t *testing.T,
	boxStatus int,
	boxBody string,
	pick func(call int) (int, string),
) (*httptest.Server, *grounderRecorder) {
	t.Helper()
	rec := &grounderRecorder{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("read body: %v", err)
		}
		var req grounderWireRequest
		if err := json.Unmarshal(body, &req); err != nil {
			t.Errorf("decode request: %v", err)
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		if len(req.Queries) == 0 {
			t.Errorf("empty queries")
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		query := req.Queries[0]
		w.Header().Set("Content-Type", "application/json")
		switch query.Kind {
		case KindBox:
			rec.mu.Lock()
			rec.boxCalls++
			rec.boxInstructions = append(rec.boxInstructions, query.Instructions)
			rec.mu.Unlock()
			w.WriteHeader(boxStatus)
			writeTestBody(t, w, boxBody)
		case KindChoice:
			rec.mu.Lock()
			rec.choiceCalls++
			call := rec.choiceCalls
			rec.mu.Unlock()
			var options []struct {
				Label string `json:"label"`
			}
			if err := json.Unmarshal(query.Criteria, &options); err != nil {
				t.Errorf("decode choice criteria: %v", err)
			}
			labels := make([]string, 0, len(options))
			for _, option := range options {
				labels = append(labels, option.Label)
			}
			raw, err := base64.StdEncoding.DecodeString(req.Image.Data)
			if err != nil {
				t.Errorf("decode image data: %v", err)
			}
			config, err := png.DecodeConfig(bytes.NewReader(raw))
			if err != nil {
				t.Errorf("decode image config: %v", err)
			}
			rec.mu.Lock()
			rec.choiceCriteria = append(rec.choiceCriteria, labels)
			rec.choiceDims = append(rec.choiceDims, image.Pt(config.Width, config.Height))
			rec.choiceInstructions = append(rec.choiceInstructions, query.Instructions)
			rec.mu.Unlock()
			index, label := pick(call)
			probs := make([]float64, len(labels))
			for i := range probs {
				probs[i] = 0.01
			}
			if index >= 0 && index < len(probs) {
				probs[index] = 0.9
			}
			probsJSON, marshalErr := json.Marshal(probs)
			if marshalErr != nil {
				t.Errorf("marshal choice probs: %v", marshalErr)
			}
			payload := fmt.Sprintf(
				`{"supports_box":false,"latency_ms":1,"results":{%q:{"id":%q,"kind":"choice",`+
					`"choice_index":%d,"choice_label":%q,"choice_probs":%s,"confidence":0.9}}}`,
				query.ID, query.ID, index, label, probsJSON)
			w.WriteHeader(http.StatusOK)
			writeTestBody(t, w, payload)
		default:
			t.Errorf("unexpected query kind %q", query.Kind)
			w.WriteHeader(http.StatusBadRequest)
		}
	}))
	t.Cleanup(server.Close)
	return server, rec
}

func boxResponseBody(supports, found bool, foundProb float64) string {
	supportsText := "false"
	if supports {
		supportsText = "true"
	}
	boxText := "null"
	foundText := "false"
	if found {
		foundText = "true"
		boxText = `{"left":0.2,"top":0.25,"right":0.4,"bottom":0.75}`
	}
	return fmt.Sprintf(
		`{"supports_box":%s,"latency_ms":1,"results":{"locate":{"id":"locate","kind":"box",`+
			`"found":%s,"found_prob":%v,"confidence":0.8,"box":%s}}}`,
		supportsText, foundText, foundProb, boxText)
}

func grounderFor(t *testing.T, serverURL string, opts ...GrounderOption) *Grounder {
	t.Helper()
	client, err := NewSystemOneClient(serverURL)
	if err != nil {
		t.Fatalf("NewSystemOneClient: %v", err)
	}
	grounder, err := NewGrounder(client, opts...)
	if err != nil {
		t.Fatalf("NewGrounder: %v", err)
	}
	return grounder
}

func solidFrame(width, height int, bounds image.Rectangle) capture.Frame {
	img := image.NewRGBA(image.Rect(0, 0, width, height))
	col := color.RGBA{R: 120, G: 90, B: 60, A: 255}
	for y := range height {
		for x := range width {
			img.SetRGBA(x, y, col)
		}
	}
	return capture.Frame{Image: img, Bounds: bounds}
}

func fixedPick(index int, label string) func(int) (int, string) {
	return func(int) (int, string) { return index, label }
}

func TestGrounderNativeFound(t *testing.T) {
	server, rec := newGrounderServer(t, http.StatusOK, boxResponseBody(true, true, 0.95), fixedPick(0, "1"))
	// 900x600 frame at a negative origin. Box centre is (0.3, 0.5):
	// x = -1000 + round(0.3*899) = -730; y = -500 + round(0.5*599) = -200.
	frame := solidFrame(900, 600, image.Rect(-1000, -500, -100, 100))
	grounder := grounderFor(t, server.URL)
	result, err := grounder.Locate(context.Background(), frame, "Export button")
	if err != nil {
		t.Fatalf("Locate: %v", err)
	}
	if result.Point != image.Pt(-730, -200) {
		t.Fatalf("point = %v, want (-730,-200)", result.Point)
	}
	if result.UsedGrid {
		t.Fatal("UsedGrid = true on native path")
	}
	if result.Box == nil || *result.Box != (Box{Left: 0.2, Top: 0.25, Right: 0.4, Bottom: 0.75}) {
		t.Fatalf("box = %+v", result.Box)
	}
	if result.FoundProb != 0.95 {
		t.Fatalf("FoundProb = %v, want 0.95", result.FoundProb)
	}
	boxCalls, choiceCalls := rec.snapshot()
	if boxCalls != 1 || choiceCalls != 0 {
		t.Fatalf("calls box=%d choice=%d, want 1/0", boxCalls, choiceCalls)
	}
	if len(rec.boxInstructions) != 1 || rec.boxInstructions[0] != "Export button" {
		t.Fatalf("box instructions = %v, want target text", rec.boxInstructions)
	}
}

func TestGrounderNativeNotFound(t *testing.T) {
	server, _ := newGrounderServer(t, http.StatusOK, boxResponseBody(true, false, 0.2), fixedPick(0, "1"))
	frame := solidFrame(900, 600, image.Rect(0, 0, 900, 600))
	result, err := grounderFor(t, server.URL).Locate(context.Background(), frame, "Missing thing")
	if !errors.Is(err, ErrTargetNotFound) {
		t.Fatalf("error = %v, want ErrTargetNotFound", err)
	}
	if result.FoundProb != 0.2 {
		t.Fatalf("FoundProb = %v, want 0.2", result.FoundProb)
	}
	if result.Point != (image.Point{}) {
		t.Fatalf("point = %v, want zero on not-found", result.Point)
	}
	if result.UsedGrid {
		t.Fatal("UsedGrid = true on native not-found")
	}
}

func TestGrounderNativeBelowCustomThreshold(t *testing.T) {
	server, _ := newGrounderServer(t, http.StatusOK, boxResponseBody(true, true, 0.9), fixedPick(0, "1"))
	frame := solidFrame(900, 600, image.Rect(0, 0, 900, 600))
	grounder := grounderFor(t, server.URL, WithFoundThreshold(0.95))
	_, err := grounder.Locate(context.Background(), frame, "Dim button")
	if !errors.Is(err, ErrTargetNotFound) {
		t.Fatalf("error = %v, want ErrTargetNotFound below threshold", err)
	}
}

func TestGrounderGridFallback(t *testing.T) {
	run := func(t *testing.T, boxStatus int, boxBody string) {
		t.Helper()
		pick := func(call int) (int, string) {
			if call == 1 {
				return 4, "5"
			}
			return 8, "9"
		}
		server, rec := newGrounderServer(t, boxStatus, boxBody, pick)
		// 900x600 at (100,50). Pass1 cell 5 is col1=1,row1=1; pass2
		// cell 9 is col2=2,row2=2. fx=fy=(1+(2+0.5)/3)/3=11/18.
		// x = 100+round(11/18*899)=649; y = 50+round(11/18*599)=416.
		frame := solidFrame(900, 600, image.Rect(100, 50, 1000, 650))
		before := append([]byte(nil), frame.Image.Pix...)
		result, err := grounderFor(t, server.URL).Locate(context.Background(), frame, "Export button")
		if err != nil {
			t.Fatalf("Locate: %v", err)
		}
		if !result.UsedGrid {
			t.Fatal("UsedGrid = false on grid path")
		}
		if result.Point != image.Pt(649, 416) {
			t.Fatalf("point = %v, want (649,416) from composed fractions", result.Point)
		}
		if result.Box != nil {
			t.Fatalf("grid box = %+v, want nil", result.Box)
		}
		boxCalls, choiceCalls := rec.snapshot()
		if boxCalls != 1 || choiceCalls != 2 {
			t.Fatalf("calls box=%d choice=%d, want 1/2", boxCalls, choiceCalls)
		}
		wantLabels := []string{"1", "2", "3", "4", "5", "6", "7", "8", "9", "not_visible"}
		if len(rec.choiceCriteria) != 2 {
			t.Fatalf("choice criteria passes = %d, want 2", len(rec.choiceCriteria))
		}
		for pass, labels := range rec.choiceCriteria {
			if len(labels) != len(wantLabels) {
				t.Fatalf("pass %d labels = %v", pass, labels)
			}
			for i := range wantLabels {
				if labels[i] != wantLabels[i] {
					t.Fatalf("pass %d label[%d] = %q, want frozen %q", pass, i, labels[i], wantLabels[i])
				}
			}
		}
		wantDims := []image.Point{image.Pt(900, 600), image.Pt(300, 200)}
		if len(rec.choiceDims) != 2 || rec.choiceDims[0] != wantDims[0] || rec.choiceDims[1] != wantDims[1] {
			t.Fatalf("choice image dims = %v, want %v (pass2 is the cell crop)", rec.choiceDims, wantDims)
		}
		for _, instructions := range rec.choiceInstructions {
			if !strings.Contains(instructions, "Export button") {
				t.Fatalf("grid instructions %q do not name the target", instructions)
			}
		}
		if !bytes.Equal(frame.Image.Pix, before) {
			t.Fatal("grid path mutated frame.Image")
		}
	}

	t.Run("box unsupported error", func(t *testing.T) {
		run(t, http.StatusBadRequest,
			`{"error":{"code":"box_unsupported","message":"no box","query_id":"locate"}}`)
	})
	t.Run("supports_box false response", func(t *testing.T) {
		run(t, http.StatusOK, boxResponseBody(false, true, 0.95))
	})
}

func TestGrounderGridPass1NotVisible(t *testing.T) {
	server, rec := newGrounderServer(t, http.StatusOK, boxResponseBody(false, true, 0.95), fixedPick(9, "not_visible"))
	frame := solidFrame(900, 600, image.Rect(0, 0, 900, 600))
	_, err := grounderFor(t, server.URL).Locate(context.Background(), frame, "Absent thing")
	if !errors.Is(err, ErrTargetNotFound) {
		t.Fatalf("error = %v, want ErrTargetNotFound", err)
	}
	_, choiceCalls := rec.snapshot()
	if choiceCalls != 1 {
		t.Fatalf("choice calls = %d, want exactly 1 (no second pass)", choiceCalls)
	}
}

func TestGrounderChoiceLabelMismatch(t *testing.T) {
	server, _ := newGrounderServer(t, http.StatusOK, boxResponseBody(false, true, 0.95), fixedPick(0, "2"))
	frame := solidFrame(900, 600, image.Rect(0, 0, 900, 600))
	_, err := grounderFor(t, server.URL).Locate(context.Background(), frame, "Export button")
	if !errors.Is(err, ErrInvalidResponse) {
		t.Fatalf("error = %v, want ErrInvalidResponse for label/index mismatch", err)
	}
	if errors.Is(err, ErrTargetNotFound) {
		t.Fatalf("error = %v, must not be reported as not found", err)
	}
}

func TestGrounderInvalidArguments(t *testing.T) {
	server, rec := newGrounderServer(t, http.StatusOK, boxResponseBody(true, true, 0.95), fixedPick(0, "1"))
	grounder := grounderFor(t, server.URL)
	frame := solidFrame(10, 10, image.Rect(0, 0, 10, 10))

	if _, err := grounder.Locate(context.Background(), frame, ""); !errors.Is(err, ErrInvalidTarget) {
		t.Fatalf("empty target error = %v, want ErrInvalidTarget", err)
	}
	nilFrame := capture.Frame{Bounds: image.Rect(0, 0, 10, 10)}
	if _, err := grounder.Locate(context.Background(), nilFrame, "thing"); !errors.Is(err, ErrNilImage) {
		t.Fatalf("nil image error = %v, want ErrNilImage", err)
	}
	boxCalls, choiceCalls := rec.snapshot()
	if boxCalls+choiceCalls != 0 {
		t.Fatalf("server called for invalid grounder arguments: box=%d choice=%d", boxCalls, choiceCalls)
	}

	client, err := NewSystemOneClient(server.URL)
	if err != nil {
		t.Fatalf("NewSystemOneClient: %v", err)
	}
	if _, err := NewGrounder(client, WithFoundThreshold(1.5)); !errors.Is(err, ErrInvalidOption) {
		t.Fatalf("bad threshold error = %v, want ErrInvalidOption", err)
	}
	if _, err := NewGrounder(nil); !errors.Is(err, ErrNilClient) {
		t.Fatalf("nil client error = %v, want ErrNilClient", err)
	}
}
