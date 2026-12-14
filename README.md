# satlib-agent (Satourihassene/base-agent)

Independent AI model, LoRA adapter, and training lifecycle repository for **satlibskill**.

## Golden Architectural Rule
> **There can be Base (satlibskill) without satlib-agent, but there can NEVER be satlib-agent without Base.**

- **Base Gateway:** [Satourihassene/my-download-server](https://github.com/Satourihassene/my-download-server) (https://my-download-server.onrender.com/api/agent/releases/latest)
- **Signed Manifest:** eleases/agent_latest.json (Ed25519 verified against d25519_public.hex)
- **Update Policy:**
  - Base updates first and is always mandatory.
  - First-time satlib-agent install is optional (optional_first_install: true).
  - Once installed, satlib-agent updates are mandatory (mandatory_update_when_installed: true) unless the user explicitly removes satlib-agent to return to Base-only mode.
