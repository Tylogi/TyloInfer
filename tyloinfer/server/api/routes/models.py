"""Model, artifact, hub, and cluster routes."""

from __future__ import annotations

import asyncio
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Path, Query, Response

from tyloinfer.server.api.dependencies import ServiceDependency
from tyloinfer.server.api.routes import ERROR_RESPONSES
from tyloinfer.server.protocol.analysis import CheckpointAnalysis
from tyloinfer.server.protocol.models import (
    ArtifactLineageList,
    CreateRemoteNodeRequest,
    DeleteWorkspaceArtifactRequest,
    DeleteModelRequest,
    ModelDeletionPlan,
    HubModelInfo,
    HubModelSearchResult,
    HubReferenceRequest,
    HubDownloadProbeRequest,
    HubDownloadReuseRequest,
    HubDownloadReuseResponse,
    ModelArtifactList,
    ModelCacheProfile,
    ModelDirectoryList,
    ModelLoadRequest,
    ModelUnloadRequest,
    OfficialModelList,
    OpenModelDirectoryRequest,
    OpenModelDirectoryResult,
    OperationAccepted,
    RegisterModelDirectoryRequest,
    ConfigureDownloadDirectoryRequest,
    RemoteNodeList,
    RemoteNodeResource,
    UpdateRemoteNodeRequest,
)
from tyloinfer.server.services.service import ServiceError

hub_router = APIRouter()
router = APIRouter()


@hub_router.post('/api/v1/hub/download-sources/probe', responses=ERROR_RESPONSES, tags=['models'])
async def probe_download_sources(service: ServiceDependency, body: HubDownloadProbeRequest) -> dict[str, Any]:
    return await service.hub_catalog.probe_download_sources(body.sources)


@hub_router.post('/api/v1/hub/download-reuse', response_model=HubDownloadReuseResponse,
                 responses=ERROR_RESPONSES, tags=['models'])
async def download_reuse(service: ServiceDependency, body: HubDownloadReuseRequest) -> HubDownloadReuseResponse:
    from server.services.hub import HubError
    from server.services.jobs import JobExecutionError
    if service.tool_handlers is None:
        raise ServiceError(422, 'download_unavailable', 'Model downloads are unavailable on this server.')
    try:
        info = await service.hub_catalog.download_files(body.provider, body.repo_id, body.revision)
        reusable = await asyncio.to_thread(service.tool_handlers.download_reuse,
                                          body.destination, body.download_directory, info.files)
        return HubDownloadReuseResponse(reusable_files=reusable)
    except JobExecutionError as error:
        raise ServiceError(422, error.detail.code, error.detail.message) from error
    except (HubError, asyncio.TimeoutError) as error:
        raise ServiceError(502, 'model_hub_error', 'Could not check reusable model files.', retryable=True) from error

@hub_router.get("/api/v1/hub/download-directory", responses=ERROR_RESPONSES, tags=["models"])
async def download_directory(service: ServiceDependency) -> dict[str, str | int | bool | None]:
    return await asyncio.to_thread(service.tool_handlers.download_directory_status)


@hub_router.put("/api/v1/hub/download-directory", responses=ERROR_RESPONSES, tags=["models"])
async def configure_download_directory(service: ServiceDependency, body: ConfigureDownloadDirectoryRequest) -> dict[str, str | int | bool | None]:
    from server.state.catalog import ModelDirectoryNotFoundError
    try:
        settings = service.tool_handlers.download_directories
        directory = (service.catalog.directory_path(body.directory_id) if body.directory_id else None) if 'directory_id' in body.model_fields_set else settings.selected
        await settings.configure(directory, evict_prefix_cache=body.evict_prefix_cache)
        return await asyncio.to_thread(service.tool_handlers.download_directory_status)
    except (ModelDirectoryNotFoundError, ValueError) as error:
        raise ServiceError(400, "invalid_download_directory", str(error)) from error
    except OSError:
        raise ServiceError(500, "download_directory_save_failed", "could not save download directory") from None


@hub_router.get(
    "/api/v1/hub/official/local",
    response_model=OfficialModelList,
    responses=ERROR_RESPONSES,
    tags=["models"],
)
async def local_official_hub_models(service: ServiceDependency) -> OfficialModelList:
    return await service.local_official_hub_models()


@hub_router.get(
    "/api/v1/hub/official",
    response_model=OfficialModelList,
    responses=ERROR_RESPONSES,
    tags=["models"],
)
async def official_hub_models(
    service: ServiceDependency,
    refresh: bool = False,
) -> OfficialModelList:
    return await service.official_hub_models(refresh=refresh)


@hub_router.post(
    "/api/v1/hub/resolve",
    response_model=HubModelInfo,
    responses=ERROR_RESPONSES,
    tags=["models"],
)
async def resolve_hub_model(
    service: ServiceDependency,
    body: HubReferenceRequest,
) -> HubModelInfo:
    return await service.resolve_hub_model(body)


@hub_router.get(
    "/api/v1/hub/models",
    response_model=HubModelSearchResult,
    responses=ERROR_RESPONSES,
    tags=["models"],
)
async def search_hub_models(
    service: ServiceDependency,
    provider: Annotated[str, Query(pattern="^(huggingface|modelscope)$")],
    query: Annotated[str, Query(max_length=255)] = "",
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    format: Annotated[str, Query(pattern="^(all|tq|gguf|mlx)$")] = "all",
    sort: Annotated[str, Query(pattern="^(relevance|downloads|likes|updated)$")] = "downloads",
    formats: Annotated[str | None, Query(pattern="^(tq|gguf|mlx)(,(tq|gguf|mlx))*$")] = None,
    direction: Annotated[str, Query(pattern="^(asc|desc)$")] = "desc",
    cursor: Annotated[str | None, Query(min_length=16, max_length=64, pattern="^[A-Za-z0-9_-]+$")] = None,
    browse: bool = False,
) -> HubModelSearchResult:
    return await service.search_hub_models(provider, query, limit, format, sort,
        formats=formats, direction=direction, cursor=cursor, browse=browse)


@hub_router.get(
    "/api/v1/hub/models/{provider}/{owner}/{name}/readme",
    responses=ERROR_RESPONSES,
    tags=["models"],
)
async def hub_model_readme(
    service: ServiceDependency,
    provider: Annotated[str, Path(pattern="^(huggingface|modelscope)$")],
    owner: Annotated[str, Path(pattern="^[A-Za-z0-9_.-]+$")],
    name: Annotated[str, Path(pattern="^[A-Za-z0-9_.-]+$")],
    revision: Annotated[str | None, Query(max_length=255)] = None,
) -> dict[str, str | None]:
    return await service.hub_model_readme(provider, f"{owner}/{name}", revision)


@hub_router.get(
    "/api/v1/hub/models/{provider}/{owner}/{name}",
    response_model=HubModelInfo,
    responses=ERROR_RESPONSES,
    tags=["models"],
)
async def hub_model_info(
    service: ServiceDependency,
    provider: str,
    owner: str,
    name: str,
    revision: Annotated[str | None, Query(max_length=255)] = None,
) -> HubModelInfo:
    if provider not in {"huggingface", "modelscope"}:
        raise ServiceError(404, "model_hub_not_found", provider)
    return await service.hub_model_info(provider, f"{owner}/{name}", revision)


@router.post(
    "/api/v1/models/load",
    response_model=OperationAccepted,
    status_code=202,
    responses=ERROR_RESPONSES,
    tags=["models"],
)
async def load_model(service: ServiceDependency, body: ModelLoadRequest) -> OperationAccepted:
    return await service.load_model(body)


@router.get(
    "/api/v1/models",
    response_model=ModelArtifactList,
    responses=ERROR_RESPONSES,
    tags=["models"],
)
async def model_artifacts(service: ServiceDependency, refresh: bool = False, include_components: bool = False) -> ModelArtifactList:
    return await service.model_artifacts(refresh=refresh, include_components=True) if include_components else await service.model_artifacts(refresh=refresh)


@router.get(
    "/api/v1/models/directories",
    response_model=ModelDirectoryList,
    responses=ERROR_RESPONSES,
    tags=["models"],
)
async def model_directories(
    service: ServiceDependency,
    directory_id: Annotated[
        str | None,
        Query(pattern=r"^[0-9a-f]{32}$"),
    ] = None,
    path: Annotated[
        str | None,
        Query(min_length=1, max_length=4096),
    ] = None,
) -> ModelDirectoryList:
    return await service.model_directories(directory_id=directory_id, path=path)


@router.post(
    "/api/v1/models/directories/open",
    response_model=OpenModelDirectoryResult,
    responses=ERROR_RESPONSES,
    tags=["models"],
)
async def open_model_directory(service: ServiceDependency, body: OpenModelDirectoryRequest) -> OpenModelDirectoryResult:
    return await service.open_model_directory(body)


@router.post(
    "/api/v1/models/directories/register",
    response_model=ModelArtifactList,
    responses=ERROR_RESPONSES,
    tags=["models"],
)
async def register_model_directory(
    service: ServiceDependency,
    body: RegisterModelDirectoryRequest,
    allow_empty: bool = False,
) -> ModelArtifactList:
    return await service.register_model_directory(body, allow_empty=allow_empty)


@router.get(
    "/api/v1/models/{model_id}/directory",
    response_model=ModelDirectoryList,
    responses=ERROR_RESPONSES,
    tags=["models"],
)
async def model_artifact_directory(service: ServiceDependency, model_id: str) -> ModelDirectoryList:
    return await service.model_artifact_directory(model_id)


@router.get("/api/v1/models/{model_id}/companion-reference", responses=ERROR_RESPONSES, tags=["models"])
async def model_companion_reference(service: ServiceDependency, model_id: Annotated[str, Path(pattern=r"^[0-9a-f]{32}$")]) -> dict[str, str]:
    return await service.model_companion_reference(model_id)


@router.get("/api/v1/models/{model_id}/deletion", response_model=ModelDeletionPlan, responses=ERROR_RESPONSES, tags=["models"])
async def model_deletion_plan(service: ServiceDependency, model_id: str) -> ModelDeletionPlan:
    return await service.model_deletion_plan(model_id)


@router.post("/api/v1/models/{model_id}/delete", responses=ERROR_RESPONSES, tags=["models"])
async def delete_model_artifact(service: ServiceDependency, model_id: str, body: DeleteModelRequest) -> dict[str, int]:
    return await service.delete_model_artifact(model_id, body.token)


@router.get("/api/v1/models/{model_id}/cache-profile", response_model=ModelCacheProfile | None,
            responses=ERROR_RESPONSES, tags=["models"])
async def model_cache_profile(service: ServiceDependency, model_id: str,
    include_recurrent: bool = False) -> ModelCacheProfile | None:
    return await service.model_cache_profile(model_id, include_recurrent=include_recurrent)


@router.get("/api/v1/models/{model_id}/load-plan", response_model=ModelLoadPlan,
            responses=ERROR_RESPONSES, tags=["models"])
async def model_load_plan(service: ServiceDependency, model_id: str,
    reserve: Annotated[int, Query(ge=5, le=20)] = 10,
    context_size: Annotated[int | None, Query(ge=512, le=2147483647)] = None,
    precision: float | None = None, preallocate: bool = True,
    device: Annotated[str | None, Query(max_length=64, pattern=r"^[A-Za-z0-9_-]+$")] = None,
    streamed_jev: bool = True, ssd_kv: bool = False, ram_preallocated: bool = True) -> ModelLoadPlan:
    if reserve not in (5, 10, 20):
        raise ServiceError(422, "invalid_memory_reserve", "Memory reserve must be 5, 10 or 20 percent")
    return await service.model_load_plan(model_id, requested=context_size, reserve=reserve,
        precision=precision, preallocate=preallocate, device_ids=[device] if device else [],
        streamed_jev=streamed_jev, ssd_kv=ssd_kv, ram_preallocated=ram_preallocated)


@router.get("/api/v1/models/{model_id}/analysis", response_model=CheckpointAnalysis,
            responses=ERROR_RESPONSES, tags=["models"])
async def checkpoint_analysis(service: ServiceDependency, model_id: str) -> CheckpointAnalysis:
    return await service.checkpoint_analysis(model_id)


@router.get(
    "/api/v1/artifacts/lineage",
    response_model=ArtifactLineageList,
    responses=ERROR_RESPONSES,
    tags=["models"],
)
async def artifact_lineage(
    service: ServiceDependency,
    artifact_uri: Annotated[str | None, Query(max_length=2048)] = None,
    limit: Annotated[int, Query(ge=1, le=1000)] = 200,
) -> ArtifactLineageList:
    return await service.artifact_lineage(
        artifact_uri=artifact_uri,
        limit=limit,
    )


@router.post(
    "/api/v1/artifacts/remove",
    response_model=dict[str, Any],
    responses=ERROR_RESPONSES,
    tags=["models"],
)
async def delete_workspace_artifact(
    service: ServiceDependency,
    body: DeleteWorkspaceArtifactRequest,
) -> dict[str, Any]:
    return await service.delete_workspace_artifact(body)


@router.post(
    "/api/v1/cluster/nodes",
    response_model=RemoteNodeResource,
    status_code=201,
    responses=ERROR_RESPONSES,
    tags=["cluster"],
)
async def create_remote_node(
    service: ServiceDependency, body: CreateRemoteNodeRequest
) -> RemoteNodeResource:
    return await service.create_remote_node(body)


@router.get(
    "/api/v1/cluster/nodes",
    response_model=RemoteNodeList,
    responses=ERROR_RESPONSES,
    tags=["cluster"],
)
async def remote_nodes(service: ServiceDependency, refresh: bool = False) -> RemoteNodeList:
    return await service.remote_nodes(refresh=refresh)


@router.put(
    "/api/v1/cluster/nodes/{node_id}",
    response_model=RemoteNodeResource,
    responses=ERROR_RESPONSES,
    tags=["cluster"],
)
async def update_remote_node(
    service: ServiceDependency, node_id: UUID, body: UpdateRemoteNodeRequest
) -> RemoteNodeResource:
    return await service.update_remote_node(node_id, body)


@router.delete(
    "/api/v1/cluster/nodes/{node_id}",
    status_code=204,
    responses=ERROR_RESPONSES,
    tags=["cluster"],
)
async def delete_remote_node(service: ServiceDependency, node_id: UUID) -> Response:
    await service.delete_remote_node(node_id)
    return Response(status_code=204)


@router.post(
    "/api/v1/models/unload",
    response_model=OperationAccepted,
    status_code=202,
    responses=ERROR_RESPONSES,
    tags=["models"],
)
async def unload_model(service: ServiceDependency, body: ModelUnloadRequest) -> OperationAccepted:
    return await service.unload_model(body)
