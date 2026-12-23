// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package router

import (
	"slices"
	"sort"
	"sync"
	"time"
)

const (
	recordRetention    = 5 * time.Minute
	recentCap          = 200
	maxRecords         = 5000
	metricBucketWindow = 64 * time.Second
	providerStatWindow = 60 * time.Second
	completionWindow   = 60 * time.Second
)

// RequestRecord is a single proxied inference request as captured by the proxy.
type RequestRecord struct {
	Time       time.Time
	Method     string
	Path       string
	Alias      string
	Model      string
	Provider   string
	LatMS      int
	StatusCode int
}

type MetricSample struct {
	Time   time.Time `json:"time"`
	ReqS   float64   `json:"req_s"`
	P50MS  float64   `json:"p50_ms"`
	ErrPct float64   `json:"err_pct"`
}

type RecentRequest struct {
	Time   time.Time `json:"time"`
	Method string    `json:"method"`
	Path   string    `json:"path"`
	Alias  string    `json:"alias"`
	Model  string    `json:"model"`
	LatMS  int       `json:"lat_ms"`
	Status string    `json:"status"`
}

type ProviderStat struct {
	ReqS   float64 `json:"req_s"`
	P50MS  float64 `json:"p50_ms"`
	ErrPct float64 `json:"err_pct"`
}

type CompletionStat struct {
	Count  int     `json:"count"`
	Errors int     `json:"errors"`
	ErrPct float64 `json:"err_pct"`
}

// CompletedRequests counts the last 5,000 recorded requests that finished
// in (now-60s, now], even if their starts have aged out of Recent.
type CompletedRequests struct {
	CompletionStat
	ByRoute    map[string]CompletionStat `json:"by_route"`
	ByProvider map[string]CompletionStat `json:"by_provider"`
}

// TelemetrySnapshot is the aggregated view served by GET /metrics.
type TelemetrySnapshot struct {
	Metrics       []MetricSample            `json:"metrics"`
	Recent        []RecentRequest           `json:"recent"`
	RouteMetrics  map[string][]MetricSample `json:"route_metrics"`
	ProviderStats map[string]ProviderStat   `json:"provider_stats"`
	Completed60s  CompletedRequests         `json:"completed_60s"`
}

type completion struct {
	at              time.Time
	alias, provider string
	failed          bool
}

type telemetry struct {
	mu             sync.Mutex
	records        []RequestRecord
	completions    []completion
	nextCompletion int
}

func newTelemetry() *telemetry { return &telemetry{} }

func (t *telemetry) record(rec RequestRecord) {
	done := completion{at: time.Now().UTC(), alias: rec.Alias, provider: rec.Provider, failed: rec.StatusCode >= 400}
	t.mu.Lock()
	defer t.mu.Unlock()
	t.records = append(t.records, rec)
	if len(t.records) > maxRecords {
		t.records = t.records[len(t.records)-maxRecords:]
	}
	if len(t.completions) < maxRecords {
		t.completions = append(t.completions, done)
	} else {
		t.completions[t.nextCompletion] = done
		t.nextCompletion = (t.nextCompletion + 1) % maxRecords
	}
}

func (t *telemetry) snapshot(now time.Time) TelemetrySnapshot {
	live, completed := t.liveRecords(now)
	snap := newTelemetrySnapshot()
	snap.Completed60s = aggregateCompletions(completed, now)
	overall, perRoute, providerWindow := aggregateTelemetryRecords(&snap, live, now)
	if len(snap.Recent) > recentCap {
		snap.Recent = snap.Recent[len(snap.Recent)-recentCap:]
	}
	snap.Metrics = bucketsToSamples(overall)
	for alias, buckets := range perRoute {
		snap.RouteMetrics[alias] = bucketsToSamples(buckets)
	}
	for provider, b := range providerWindow {
		snap.ProviderStats[provider] = ProviderStat{
			ReqS: float64(len(b.lats)) / providerStatWindow.Seconds(), P50MS: float64(median(b.lats)), ErrPct: b.errPct(),
		}
	}
	return snap
}

func (t *telemetry) liveRecords(now time.Time) ([]RequestRecord, []completion) {
	t.mu.Lock()
	defer t.mu.Unlock()
	live := make([]RequestRecord, 0, len(t.records))
	for _, rec := range t.records {
		if rec.Time.After(now.Add(-recordRetention)) {
			live = append(live, rec)
		}
	}
	t.records = append(t.records[:0], live...)
	return live, slices.Clone(t.completions)
}

func aggregateCompletions(records []completion, now time.Time) CompletedRequests {
	result := CompletedRequests{
		ByRoute:    map[string]CompletionStat{},
		ByProvider: map[string]CompletionStat{},
	}
	start := now.Add(-completionWindow)
	for _, rec := range records {
		if !rec.at.After(start) || rec.at.After(now) {
			continue
		}
		result.CompletionStat = result.CompletionStat.add(rec.failed)
		result.ByRoute[rec.alias] = result.ByRoute[rec.alias].add(rec.failed)
		result.ByProvider[rec.provider] = result.ByProvider[rec.provider].add(rec.failed)
	}
	return result
}

func (s CompletionStat) add(failed bool) CompletionStat {
	s.Count++
	if failed {
		s.Errors++
	}
	s.ErrPct = float64(s.Errors) * 100 / float64(s.Count)
	return s
}

func newTelemetrySnapshot() TelemetrySnapshot {
	return TelemetrySnapshot{
		Metrics:       []MetricSample{},
		Recent:        []RecentRequest{},
		RouteMetrics:  map[string][]MetricSample{},
		ProviderStats: map[string]ProviderStat{},
	}
}

func aggregateTelemetryRecords(snap *TelemetrySnapshot, live []RequestRecord, now time.Time) (map[int64]*bucket, map[string]map[int64]*bucket, map[string]*bucket) {
	metricStart := now.Add(-metricBucketWindow)
	overall := map[int64]*bucket{}
	perRoute := map[string]map[int64]*bucket{}
	providerWindow := map[string]*bucket{}
	provStart := now.Add(-providerStatWindow)

	for _, rec := range live {
		snap.Recent = append(snap.Recent, RecentRequest{
			Time:   rec.Time,
			Method: rec.Method,
			Path:   rec.Path,
			Alias:  rec.Alias,
			Model:  rec.Model,
			LatMS:  rec.LatMS,
			Status: statusLabel(rec.StatusCode),
		})
		if rec.Time.After(metricStart) {
			sec := rec.Time.Truncate(time.Second).Unix()
			addBucket(overall, sec, rec)
			if perRoute[rec.Alias] == nil {
				perRoute[rec.Alias] = map[int64]*bucket{}
			}
			addBucket(perRoute[rec.Alias], sec, rec)
		}
		if rec.Time.After(provStart) {
			if providerWindow[rec.Provider] == nil {
				providerWindow[rec.Provider] = &bucket{}
			}
			providerWindow[rec.Provider].add(rec)
		}
	}
	return overall, perRoute, providerWindow
}

type bucket struct {
	lats []int
	errs int
}

func (b *bucket) add(rec RequestRecord) {
	b.lats = append(b.lats, rec.LatMS)
	if rec.StatusCode >= 400 {
		b.errs++
	}
}

func (b *bucket) errPct() float64 {
	if len(b.lats) == 0 {
		return 0
	}
	return float64(b.errs) * 100 / float64(len(b.lats))
}

func addBucket(m map[int64]*bucket, sec int64, rec RequestRecord) {
	if m[sec] == nil {
		m[sec] = &bucket{}
	}
	m[sec].add(rec)
}

func bucketsToSamples(m map[int64]*bucket) []MetricSample {
	out := make([]MetricSample, 0, len(m))
	for sec, b := range m {
		out = append(out, MetricSample{
			Time:   time.Unix(sec, 0).UTC(),
			ReqS:   float64(len(b.lats)),
			P50MS:  float64(median(b.lats)),
			ErrPct: b.errPct(),
		})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Time.Before(out[j].Time) })
	return out
}

func median(values []int) int {
	if len(values) == 0 {
		return 0
	}
	sorted := append([]int(nil), values...)
	sort.Ints(sorted)
	return sorted[len(sorted)/2]
}

func statusLabel(code int) string {
	if code >= 400 {
		return "error"
	}
	return "ok"
}
