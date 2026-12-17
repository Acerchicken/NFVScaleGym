FROM golang:1.22-alpine AS build
WORKDIR /src
COPY go_src/ ./
RUN CGO_ENABLED=0 go build -o /out/fw_l4 ./cmd/fw_l4

FROM alpine:3.20
RUN apk add --no-cache nftables iptables iptables-legacy nginx iproute2 curl
COPY --from=build /out/fw_l4 /usr/local/bin/fw_l4
COPY firewall/rules.nft /etc/firewall/rules.nft
COPY firewall/nginx_waf.conf /etc/firewall/nginx_waf.conf
COPY firewall/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN sed -i 's/\r$//' /usr/local/bin/entrypoint.sh /etc/firewall/rules.nft /etc/firewall/nginx_waf.conf \
    && chmod +x /usr/local/bin/entrypoint.sh \
    && mkdir -p /run/nginx /var/log/nginx

EXPOSE 9000/udp 8080/tcp 9100/tcp
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
