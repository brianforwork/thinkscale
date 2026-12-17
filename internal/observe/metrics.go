package observe

import (
	"context"
	"net/http"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promhttp"
)

var schedulerDuration = prometheus.NewHistogram(prometheus.HistogramOpts{
	Name:    "thinkscale_scheduler_duration_seconds",
	Help:    "Time spent evaluating and admitting prepared work, including database calls.",
	Buckets: []float64{0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1, 5},
})
var recoveryDelay = prometheus.NewHistogram(prometheus.HistogramOpts{
	Name:    "thinkscale_recovery_delay_seconds",
	Help:    "Time from lease expiry to detection for a reconciled inference dispatch.",
	Buckets: []float64{0.01, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60},
})

func ObserveScheduler(start time.Time) { schedulerDuration.Observe(time.Since(start).Seconds()) }
func ObserveRecovery(seconds float64)  { recoveryDelay.Observe(seconds) }

type Counts func(context.Context) (queued int64, reserved float64, err error)

func MetricsHandler(read Counts) http.Handler {
	registry := prometheus.NewRegistry()
	registry.MustRegister(schedulerDuration, recoveryDelay, &ledgerCollector{
		read:  read,
		queue: prometheus.NewDesc("thinkscale_queue_depth", "Number of queued jobs across batches.", nil, nil),
		reserved: prometheus.NewDesc("thinkscale_outstanding_reserved_tokens",
			"Number of outstanding reserved tokens across batches.", nil, nil),
	})
	return promhttp.HandlerFor(registry, promhttp.HandlerOpts{})
}

type ledgerCollector struct {
	read            Counts
	queue, reserved *prometheus.Desc
}

func (c *ledgerCollector) Describe(ch chan<- *prometheus.Desc) {
	ch <- c.queue
	ch <- c.reserved
}

func (c *ledgerCollector) Collect(ch chan<- prometheus.Metric) {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	queued, reserved, err := c.read(ctx)
	if err != nil {
		ch <- prometheus.NewInvalidMetric(c.queue, err)
		return
	}
	ch <- prometheus.MustNewConstMetric(c.queue, prometheus.GaugeValue, float64(queued))
	ch <- prometheus.MustNewConstMetric(c.reserved, prometheus.GaugeValue, reserved)
}
