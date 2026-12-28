# Agent integration

The TyloInfer Agent product runs the complete official DSH Host with external TyloInfer Host and Client plugins. See the [setup guide](../guide/agent.md) for the DSH CLI and plugin commands. DSH owns sessions, tasks, settings, providers, permissions and credentials. The plugin uses the [Native Host](../architecture/csrc/host/README.md) for inference and connects over a private local socket. Existing user data is not automatically converted into native DSH sessions.

The former `/api/v1/agent` routes have been retired. Existing profiles and credentials are left in place.

Standalone Studio remains an independent inference desktop application and WebUI; its display settings and build do not depend on the Agent Client.

The supported fixed operations are described in [model management](agent/model-bridge.md), [page reads](agent/inference-pages.md), [maintenance](agent/maintenance-bridge.md), [model and download actions](agent/model-actions.md), and [restricted configuration](agent/product-boundaries.md). Only explicit user actions may submit writes; inventory reads and reconnects never load weights or replay a write.

The standalone Agent and DS Bot `0.3.8` have been verified for Web chat against a loaded TyloInfer model on DSH `0.2.2-rc.2`.
