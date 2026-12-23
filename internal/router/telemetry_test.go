// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package router

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"
)

func TestTelemetrySlowCompletions(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		p := NewProxy(Config{
			Routes: map[string]Route{
				"chat":  {Provider: "a", Model: "m", Timeout: 600},
				"parse": {Provider: "b", Capability: CapabilityParser, Timeout: 600},
			},
			Providers: map[string]Provider{
				"a": {Type: "openai", BaseURL: "https://chat.invalid"},
				"b": {Type: "local", BaseURL: "https://parser.invalid"},
			},
		})
		p.client.Transport = nvidiaTransport(func(r *http.Request) (*http.Response, error) {
			defer r.Body.Close()
			code := http.StatusOK
			if r.URL.Host == "chat.invalid" {
				time.Sleep(65 * time.Second)
				code = http.StatusGatewayTimeout
			} else {
				time.Sleep(301 * time.Second)
			}
			return &http.Response{StatusCode: code, Body: io.NopCloser(strings.NewReader("{}"))}, nil
		})
		checkSlowCompletion(t, p, "/v1/chat/completions", `{"model":"chat","messages":[]}`, 504, 1)
		checkSlowCompletion(t, p, "/v1/completions", `{"model":"parse","image":"test"}`, 200, 0)
	})
}

func checkSlowCompletion(t *testing.T, p *Proxy, path, body string, status, recent int) {
	t.Helper()
	start := time.Now().UTC()
	if w := postJSON(p, path, body); w.Code != status {
		t.Fatalf("%s status=%d, want %d", path, w.Code, status)
	}
	w := httptest.NewRecorder()
	p.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/metrics", nil))
	t.Logf("%s after %v: %s", path, time.Since(start), w.Body)
	var snap struct {
		StatusInfo
		Completed struct {
			Count  int     `json:"count"`
			ErrPct float64 `json:"err_pct"`
		} `json:"completed_60s"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &snap); err != nil {
		t.Fatal(err)
	}
	if snap.Recent == nil || snap.Metrics == nil || snap.RouteMetrics == nil || snap.ProviderStats == nil {
		t.Fatal("missing legacy metrics fields")
	}
	if len(snap.Recent) != recent || len(snap.Metrics)+len(snap.RouteMetrics)+len(snap.ProviderStats) != 0 {
		t.Fatal("start windows changed")
	}
	if recent == 1 && !snap.Recent[0].Time.Equal(start) {
		t.Error("recent time is not the request start")
	}
	wantErr := 0.0
	if status >= 400 {
		wantErr = 100
	}
	if snap.Completed.Count != 1 || snap.Completed.ErrPct != wantErr {
		t.Errorf("completed_60s=%+v, want count 1 and err_pct %v", snap.Completed, wantErr)
	}
}

func TestTelemetryCompletionWindow(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		tel := newTelemetry()
		end := time.Now().UTC()
		start := end.Add(-2 * time.Second)
		tel.record(RequestRecord{Time: start, Alias: "chat", Provider: "a", StatusCode: 400})
		tel.record(RequestRecord{Time: start, Alias: "parse", Provider: "b", StatusCode: 200})
		if got := tel.snapshot(end.Add(-time.Nanosecond)).Completed60s.Count; got != 0 {
			t.Fatalf("future completions = %d", got)
		}
		snap := tel.snapshot(end)
		if len(snap.Metrics) != 1 || !snap.Metrics[0].Time.Equal(start) || snap.Metrics[0].ReqS != 2 {
			t.Fatalf("start samples = %+v", snap.Metrics)
		}
		for _, at := range []time.Time{end, end.Add(60*time.Second - time.Nanosecond)} {
			got := tel.snapshot(at).Completed60s
			if got.Count != 2 || got.Errors != 1 || got.ErrPct != 50 ||
				got.ByRoute["chat"].ErrPct != 100 || got.ByRoute["parse"].Count != 1 ||
				got.ByProvider["a"].ErrPct != 100 || got.ByProvider["b"].Count != 1 {
				t.Fatalf("completed at %v: %+v", at, got)
			}
		}
		expired := tel.snapshot(end.Add(60 * time.Second)).Completed60s
		if expired.Count != 0 || len(expired.ByRoute)+len(expired.ByProvider) != 0 {
			t.Fatalf("expired completions: %+v", expired)
		}
	})
}

func TestTelemetryCompletionCap(t *testing.T) {
	tel := newTelemetry()
	tel.record(RequestRecord{Time: time.Now(), StatusCode: 504})
	for i := 0; i < maxRecords; i++ {
		tel.record(RequestRecord{Time: time.Now().Add(-time.Hour), StatusCode: 200})
	}
	snap := tel.snapshot(time.Now())
	if snap.Completed60s.Count != maxRecords || snap.Completed60s.Errors != 0 || len(snap.Recent) != 0 {
		t.Fatalf("completed=%+v, recent=%d", snap.Completed60s, len(snap.Recent))
	}
}

func TestTelemetrySnapshotAggregatesPerSecond(t *testing.T) {
	tel := newTelemetry()
	base := time.Date(2026, 5, 31, 12, 0, 0, 0, time.UTC)
	tel.record(RequestRecord{Time: base, Alias: "noca/planning", Model: "m1", Provider: "p1", LatMS: 100, StatusCode: 200})
	tel.record(RequestRecord{Time: base.Add(200 * time.Millisecond), Alias: "noca/planning", Model: "m1", Provider: "p1", LatMS: 300, StatusCode: 500})
	tel.record(RequestRecord{Time: base.Add(time.Second), Alias: "noca/general", Model: "m2", Provider: "p1", LatMS: 50, StatusCode: 200})

	snap := tel.snapshot(base.Add(2 * time.Second))

	if len(snap.Metrics) != 2 {
		t.Fatalf("metrics buckets = %d, want 2", len(snap.Metrics))
	}
	first := snap.Metrics[0]
	if first.ReqS != 2 {
		t.Errorf("first bucket req_s = %v, want 2", first.ReqS)
	}
	if first.ErrPct != 50 {
		t.Errorf("first bucket err_pct = %v, want 50", first.ErrPct)
	}
	if first.P50MS != 300 {
		t.Errorf("first bucket p50_ms = %v, want 300", first.P50MS)
	}
	if got := len(snap.RouteMetrics["noca/planning"]); got != 1 {
		t.Errorf("route_metrics[planning] buckets = %d, want 1", got)
	}
	if got := len(snap.RouteMetrics["noca/general"]); got != 1 {
		t.Errorf("route_metrics[general] buckets = %d, want 1", got)
	}
}

func TestTelemetrySnapshotRecentAndStatus(t *testing.T) {
	tel := newTelemetry()
	base := time.Date(2026, 5, 31, 12, 0, 0, 0, time.UTC)
	tel.record(RequestRecord{Time: base, Method: "POST", Path: "/v1/chat/completions", Alias: "a", Model: "m", LatMS: 10, StatusCode: 200})
	tel.record(RequestRecord{Time: base.Add(time.Second), Method: "POST", Path: "/v1/chat/completions", Alias: "a", Model: "m", LatMS: 20, StatusCode: 502})

	snap := tel.snapshot(base.Add(2 * time.Second))
	if len(snap.Recent) != 2 {
		t.Fatalf("recent = %d, want 2", len(snap.Recent))
	}
	if snap.Recent[0].Status != "ok" {
		t.Errorf("recent[0] status = %q, want ok", snap.Recent[0].Status)
	}
	if snap.Recent[1].Status != "error" {
		t.Errorf("recent[1] status = %q, want error", snap.Recent[1].Status)
	}
	ps := snap.ProviderStats
	if _, ok := ps[""]; !ok && len(ps) == 0 {
		t.Errorf("provider stats should be populated")
	}
}

func TestTelemetryDropsSamplesOutsideWindow(t *testing.T) {
	tel := newTelemetry()
	base := time.Date(2026, 5, 31, 12, 0, 0, 0, time.UTC)
	tel.record(RequestRecord{Time: base, Alias: "a", LatMS: 10, StatusCode: 200})
	tel.record(RequestRecord{Time: base.Add(10 * time.Minute), Alias: "a", LatMS: 10, StatusCode: 200})

	snap := tel.snapshot(base.Add(10 * time.Minute))
	for _, m := range snap.Metrics {
		if m.Time.Before(base.Add(10*time.Minute - metricBucketWindow)) {
			t.Fatalf("metric outside window leaked: %v", m.Time)
		}
	}
	if len(snap.Recent) != 1 {
		t.Fatalf("recent kept stale request: %d", len(snap.Recent))
	}
}

func TestTelemetryRecentIsCapped(t *testing.T) {
	tel := newTelemetry()
	base := time.Date(2026, 5, 31, 12, 0, 0, 0, time.UTC)
	for i := 0; i < recentCap+50; i++ {
		tel.record(RequestRecord{Time: base.Add(time.Duration(i) * time.Millisecond), Alias: "a", LatMS: 1, StatusCode: 200})
	}
	snap := tel.snapshot(base.Add(time.Second))
	if len(snap.Recent) > recentCap {
		t.Fatalf("recent = %d, want <= %d", len(snap.Recent), recentCap)
	}
}

func TestTelemetryConcurrentRecord(t *testing.T) {
	tel := newTelemetry()
	var wg sync.WaitGroup
	for i := 0; i < 50; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			tel.record(RequestRecord{Time: time.Now(), Alias: "a", LatMS: 1, StatusCode: 200})
		}()
	}
	wg.Wait()
	_ = tel.snapshot(time.Now())
}
