FROM golang:1.22-alpine AS build
WORKDIR /src
COPY go_src/ ./
RUN CGO_ENABLED=0 go build -o /out/gen ./cmd/gen

FROM alpine:3.20
COPY --from=build /out/gen /usr/local/bin/gen
EXPOSE 8091/tcp
ENTRYPOINT ["/usr/local/bin/gen"]
