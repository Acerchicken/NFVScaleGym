FROM golang:1.22-alpine AS build
WORKDIR /src
COPY go_src/ ./
RUN CGO_ENABLED=0 go build -o /out/backend ./cmd/backend

FROM alpine:3.20
COPY --from=build /out/backend /usr/local/bin/backend
EXPOSE 9000/udp 8080/tcp
ENTRYPOINT ["/usr/local/bin/backend"]
