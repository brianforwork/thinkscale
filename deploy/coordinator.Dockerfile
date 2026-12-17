FROM golang:1.26-alpine@sha256:d8fb4fff81351d1107e8cf6e1e542e556dcb78bb55e70631c65813e4a4e685dd AS build
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY cmd cmd
COPY internal internal
COPY thinkscale/rpc thinkscale/rpc
RUN CGO_ENABLED=0 go build -trimpath -o /coordinator ./cmd/coordinator

FROM scratch
COPY --from=build /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt
COPY --from=build /coordinator /coordinator
USER 65532:65532
ENTRYPOINT ["/coordinator"]
