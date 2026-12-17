FROM golang:1.22-alpine AS build
WORKDIR /src
COPY go_src/ ./
RUN CGO_ENABLED=0 go build -o /out/lb ./cmd/lb

FROM alpine:3.20
COPY --from=build /out/lb /usr/local/bin/lb
EXPOSE 9000/udp 9001/udp 8080/tcp 8081/tcp 8090/tcp
ENTRYPOINT ["/usr/local/bin/lb"]
