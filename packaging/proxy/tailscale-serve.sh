#!/bin/sh
# Serve the EngramDB server to your tailnet only, over HTTPS, with Tailscale.
# Tailscale decides who can connect (your tailnet's devices and ACLs); the
# server itself has no authentication. See packaging/proxy/README.md.
#
# The server listens on loopback: ENGRAMDB_SERVER_LISTEN=127.0.0.1:7443.
# Tailscale forwards the tailnet name in the Host header, so list it on the
# server: ENGRAMDB_SERVER_ALLOWED_HOSTS=<machine>.<tailnet>.ts.net
set -eu

# HTTPS on port 443 of this machine's tailnet name -> the local server.
tailscale serve --bg --https=443 http://127.0.0.1:7443

# Show what is served.
tailscale serve status

# To stop serving:
#   tailscale serve --https=443 off
