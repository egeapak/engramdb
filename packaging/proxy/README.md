# Proxies in front of the EngramDB server

`engramdb serve --listen` has no authentication of its own. Anyone who reaches
a listen address can read, change and delete every memory, and what they write
replicates to every device. So the server listens on loopback (or on a tailnet
address), and something in front of it decides who gets through.

Two examples ship here. Both assume the server runs with
`ENGRAMDB_SERVER_LISTEN=127.0.0.1:7443`.

## Tailscale (`tailscale-serve.sh`)

Tailscale makes the server reachable from your tailnet only, over HTTPS, with
a certificate for `<machine>.<tailnet>.ts.net`. Your tailnet's ACLs decide
which devices may connect. Devices need no extra credentials.

1. Run `packaging/proxy/tailscale-serve.sh` on the server machine.
2. List the tailnet name on the server, because Tailscale forwards it in the
   `Host` header:
   `ENGRAMDB_SERVER_ALLOWED_HOSTS=<machine>.<tailnet>.ts.net`.
3. On each device: `engramdb remote attach https://<machine>.<tailnet>.ts.net`.

Do not use `tailscale funnel`: it opens the server to the whole internet.

## Cloudflare Tunnel and Access (`cloudflared.yml`)

The tunnel makes the server reachable at a public host name, and Cloudflare
Access refuses every request that does not carry an allowed identity.

1. Create the tunnel and its DNS record:
   `cloudflared tunnel create engramdb` and
   `cloudflared tunnel route dns engramdb memory.example.com`.
2. In Cloudflare Zero Trust, add a self-hosted Access application for
   `memory.example.com`. Add a policy with the action **Service Auth** that
   allows a service token, and create that token. Devices and agents use the
   token; a browser sign-in cannot be used by a command-line client.
3. Edit `cloudflared.yml` (host name, credentials file) and run
   `cloudflared tunnel --config cloudflared.yml run`, or install it as a
   service with `cloudflared service install`.
4. List the public host name on the server:
   `ENGRAMDB_SERVER_ALLOWED_HOSTS=memory.example.com`.
5. On each device, put the token in a file that only you can read
   (mode 0600), one `Name: value` per line:

   ```
   CF-Access-Client-Id: <id>.access
   CF-Access-Client-Secret: <secret>
   ```

   Then: `engramdb remote attach https://memory.example.com --headers-file <file>`.
   The values never appear on a command line, in a URL or in a log.

An agent that talks to `/mcp` directly needs the same two headers in its MCP
client configuration.

## Any other proxy

Any reverse proxy works when it:

- authenticates every request before it forwards it;
- forwards to the server's loopback address;
- either keeps the public `Host` header (and you list that name with
  `--allowed-host` / `ENGRAMDB_SERVER_ALLOWED_HOSTS`), or rewrites `Host` to
  the address it connects to;
- does not buffer responses: MCP answers can stream as server-sent events;
- allows request bodies up to the server's own limits (`server.max_body_bytes`,
  16 MiB, for `/mcp`; `server.max_sync_body_bytes` and
  `server.max_blob_bytes`, 64 MiB each, for `/sync/v1`).

The server reads no identity header from the proxy.
