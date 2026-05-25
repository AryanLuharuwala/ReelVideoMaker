# VM-side setup (one-time)

Your VM is the public face. The rtxserver opens a reverse SSH tunnel to it, exposing the app on a port that nginx then fronts.

## 1. Allow remote port-forward binding to 0.0.0.0

On the VM, edit `/etc/ssh/sshd_config`:

```
GatewayPorts clientspecified
ClientAliveInterval 30
ClientAliveCountMax 3
```

Restart sshd:

```bash
sudo systemctl restart ssh
```

Without `GatewayPorts clientspecified`, the `-R 0.0.0.0:8080:...` will silently bind to 127.0.0.1 only and you won't be able to reach it from the internet.

## 2. (Optional) nginx in front of the tunnel

If you want `http://your.vm/` instead of `http://your.vm:8080`, drop this into `/etc/nginx/sites-available/omni`:

```nginx
server {
    listen 80;
    server_name _;  # or your domain
    client_max_body_size 200M;

    location / {
        proxy_pass http://127.0.0.1:8080;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_read_timeout 600s;
        proxy_buffering off;          # for log streaming / mp4 progressive
    }
}
```

```bash
sudo ln -sf /etc/nginx/sites-available/omni /etc/nginx/sites-enabled/omni
sudo nginx -t && sudo systemctl reload nginx
```

For HTTPS: `sudo certbot --nginx -d your.domain` after you've pointed DNS at the VM.

## 3. (Optional) Lock the port to the tunnel user

The reverse-tunneled port (`8080`) shouldn't be open to the world directly if nginx fronts it. Keep your VM firewall closed except for 80/443 (and 22 for SSH).

## 4. Sanity check the tunnel

After the rtxserver runs `tunnel.sh`, on the VM:

```bash
ss -tlnp | grep 8080
curl -s http://127.0.0.1:8080/ | head
```

You should see a `Listen` on `*:8080` and the HTML of the app.
