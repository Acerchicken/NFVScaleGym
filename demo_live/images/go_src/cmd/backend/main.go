package main

import (
	"encoding/json"
	"log"
	"net"
	"net/http"
	"os"
	"sync/atomic"
)

var (
	udpCount  atomic.Uint64
	httpCount atomic.Uint64
)

func main() {
	udpAddr := envOr("UDP_ADDR", ":9000")
	httpAddr := envOr("HTTP_ADDR", ":8080")

	go runUDP(udpAddr)

	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"ok":true,"role":"backend"}`))
	})
	mux.HandleFunc("/stats", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]uint64{
			"udp_echoed":  udpCount.Load(),
			"http_served": httpCount.Load(),
		})
	})
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		httpCount.Add(1)
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"ok":true}`))
	})

	log.Printf("[backend] HTTP listening on %s, UDP echo on %s", httpAddr, udpAddr)
	if err := http.ListenAndServe(httpAddr, mux); err != nil {
		log.Fatalf("http server error: %v", err)
	}
}

const udpReaders = 4

func runUDP(addr string) {
	pc, err := net.ListenPacket("udp", addr)
	if err != nil {
		log.Fatalf("udp listen error: %v", err)
	}
	defer pc.Close()
	if uc, ok := pc.(*net.UDPConn); ok {
		_ = uc.SetReadBuffer(4 * 1024 * 1024)
		_ = uc.SetWriteBuffer(4 * 1024 * 1024)
	}
	// Both lanes share this backend, so one reader would become the bottleneck before the firewalls do.
	for i := 1; i < udpReaders; i++ {
		go echoUDP(pc)
	}
	echoUDP(pc)
}

func echoUDP(pc net.PacketConn) {
	buf := make([]byte, 2048)
	for {
		n, raddr, err := pc.ReadFrom(buf)
		if err != nil {
			continue
		}
		udpCount.Add(1)
		_, _ = pc.WriteTo(buf[:n], raddr)
	}
}

func envOr(k, def string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return def
}
