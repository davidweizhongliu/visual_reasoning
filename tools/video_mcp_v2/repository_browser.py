"""Pinned GitHub/Hugging Face repository research for specialist model setup.

Discovery accepts capability enums rather than evaluation text.  Every readable
repository is pinned before content is returned.  Links can only be followed
after they appeared in a previously returned pinned document.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen

from sam3_jobs import write_json
from video_evidence import artifact_path


CAPABILITY_QUERIES = {
    "action_recognition": "video action recognition inference",
    "audio_events": "audio event detection inference",
    "ball_tracking": "sports ball tracking computer vision",
    "small_fast_object_tracking": "small fast object tracking computer vision",
    "depth": "monocular video depth estimation",
    "fine_grained_action": "fine grained action recognition video",
    "human_object_interaction": "human object interaction detection video",
    "object_detection": "video object detection inference",
    "object_state": "object state recognition vision",
    "optical_flow": "optical flow video inference",
    "pose": "human pose estimation video inference",
    "video_segmentation": "video object segmentation tracking inference",
}
GITHUB_QUERIES = {
    "action_recognition": '"action recognition" video in:name,description',
    "audio_events": '"audio event detection" in:name,description',
    "ball_tracking": '"ball tracking" computer vision in:name,description',
    "small_fast_object_tracking": '"small object" tracking in:name,description',
    "depth": '"monocular depth" video in:name,description',
    "fine_grained_action": '"fine grained action recognition" in:name,description',
    "human_object_interaction": '"human object interaction" detection in:name,description',
    "object_detection": '"object detection" video inference in:name,description',
    "object_state": '"object state recognition" vision in:name,description',
    "optical_flow": '"optical flow" video in:name,description',
    "pose": '"human pose estimation" video in:name,description',
    "video_segmentation": '"video object segmentation" in:name,description',
}
HUGGINGFACE_QUERIES = {
    "action_recognition": "action-recognition",
    "audio_events": "audio-event-detection",
    "ball_tracking": "ball-tracking",
    "small_fast_object_tracking": "object-tracking",
    "depth": "depth-estimation",
    "fine_grained_action": "fine-grained-action-recognition",
    "human_object_interaction": "human-object-interaction",
    "object_detection": "object-detection",
    "object_state": "object-state-recognition",
    "optical_flow": "optical-flow",
    "pose": "pose-estimation",
    "video_segmentation": "video-object-segmentation",
}
TEXT_SUFFIXES = {
    ".md", ".rst", ".txt", ".py", ".sh", ".yaml", ".yml", ".json",
    ".toml", ".ini", ".cfg", ".conf", ".ipynb", ".cu", ".cpp", ".c",
    ".h", ".hpp", ".def", ".lock",
}
BANNED = re.compile(r"(?:^|[-_/])(fable|vstat|answer[-_ ]?key|qa[-_ ]?annotations?)(?:$|[-_/])", re.I)
URL_RE = re.compile(r"https://[^\s<>()\]\[\"']+")


def canonical_capability(value):
    """Both ball_tracking and small_fast_object_tracking are first-class research capabilities."""
    return value


def _clean_path(value: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not value and not allow_empty):
        raise ValueError("Repository path must be text")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError("Repository path must be relative and normalized")
    return path.as_posix() if value else ""


def _github_repo_name(value: str) -> str:
    """owner/name as GitHub's archive URLs need it: links copied from git submodules or clone
    commands end in .git (github.com/owner/name.git), which the API accepts but archive URLs 404 on."""
    value = value.strip().rstrip("/")
    return value[:-4] if value.lower().endswith(".git") else value


def _safe_repo_name(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", value) or BANNED.search(value):
        raise ValueError("Invalid or benchmark-related repository name")
    return value


class RepositoryBrowser:
    def __init__(self, workspace: Path):
        self.workspace = Path(workspace)
        self.path = artifact_path(self.workspace, "model_repositories.json")

    def _read(self):
        return json.loads(self.path.read_text()) if self.path.exists() else {
            "schema_version": 1, "repositories": {}, "documents": {}, "history": []}

    def _save(self, data):
        write_json(self.path, data)

    @staticmethod
    def _request_json(url: str):
        headers = {"Accept": "application/vnd.github+json", "User-Agent": "visual-reasoning-model-builder/1"}
        token = os.environ.get("GITHUB_TOKEN")
        if token:
            headers["Authorization"] = "Bearer " + token
        with urlopen(Request(url, headers=headers), timeout=30) as response:
            if int(response.headers.get("Content-Length", "0") or 0) > 2_000_000:
                raise ValueError("Repository response is too large")
            return json.load(response)

    @staticmethod
    def _key(kind: str, repo_id: str, revision: str) -> str:
        return "Q" + hashlib.sha256(f"{kind}:{repo_id}@{revision}".encode()).hexdigest()[:20]

    def _register(self, data, *, kind, repo_id, revision, capability, url, metadata=None):
        if kind == "github":
            repo_id = _github_repo_name(repo_id)
        _safe_repo_name(repo_id)
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("Repository must resolve to a full immutable commit")
        key = self._key(kind, repo_id, revision)
        entry = dict(repository_id=key, kind=kind, repo_id=repo_id, revision=revision,
                     capability=capability, url=url, metadata=metadata or {})
        data["repositories"].setdefault(key, entry)
        return data["repositories"][key]

    def search(self, capability: str, source: str = "both", limit: int = 5):
        query_capability = canonical_capability(capability)
        if query_capability not in CAPABILITY_QUERIES:
            raise ValueError("Unknown capability; use one of: " + ", ".join(sorted(CAPABILITY_QUERIES)))
        if source not in {"both", "github", "huggingface"} or type(limit) is not int or not 1 <= limit <= 10:
            raise ValueError("source must be both/github/huggingface and limit 1..10")
        data = self._read(); found = []; query = CAPABILITY_QUERIES[query_capability]
        if source in {"both", "huggingface"}:
            from huggingface_hub import HfApi
            api = HfApi(endpoint="https://huggingface.co")
            for item in api.list_models(search=HUGGINGFACE_QUERIES[query_capability],
                                        sort="downloads", limit=limit * 3):
                if BANNED.search(item.id):
                    continue
                info = api.model_info(item.id, files_metadata=False, timeout=30)
                if not info.sha or not re.fullmatch(r"[0-9a-f]{40}", info.sha):
                    continue
                found.append(self._register(data, kind="huggingface", repo_id=item.id,
                    revision=info.sha, capability=capability, url="https://huggingface.co/" + item.id,
                    metadata={"downloads": getattr(info, "downloads", None),
                              "library": getattr(info, "library_name", None)}))
                if len([x for x in found if x["kind"] == "huggingface"]) >= limit:
                    break
        if source in {"both", "github"}:
            url = "https://api.github.com/search/repositories?q=" + quote(GITHUB_QUERIES[query_capability]) + \
                  "&sort=stars&order=desc&per_page=" + str(min(30, limit * 3))
            for item in self._request_json(url).get("items", []):
                repo_id = item.get("full_name", "")
                if BANNED.search(repo_id) or item.get("fork"):
                    continue
                branch = item.get("default_branch") or "main"
                commit = self._request_json(f"https://api.github.com/repos/{repo_id}/commits/{quote(branch)}")
                revision = commit.get("sha", "")
                found.append(self._register(data, kind="github", repo_id=repo_id,
                    revision=revision, capability=capability, url="https://github.com/" + repo_id,
                    metadata={"stars": item.get("stargazers_count"), "description": item.get("description")}))
                if len([x for x in found if x["kind"] == "github"]) >= limit:
                    break
        data["history"].append({"action": "search", "capability": capability, "source": source,
                                "repository_ids": [x["repository_id"] for x in found]})
        self._save(data)
        return {"repositories": found, "query_policy": "Fixed capability query; no evaluation text was searched.",
                "next_action": "Use repository_files and repository_read on promising pinned candidates."}

    def _repo(self, data, repository_id):
        repo = data["repositories"].get(repository_id)
        if not repo:
            raise ValueError("Unknown repository_id; select a discovered or followed repository")
        return repo

    def files(self, repository_id: str, path: str = "", recursive: bool = False):
        data = self._read(); repo = self._repo(data, repository_id)
        path = _clean_path(path, allow_empty=True)
        if repo["kind"] == "huggingface":
            from huggingface_hub import HfApi
            names = HfApi(endpoint="https://huggingface.co").list_repo_files(
                repo["repo_id"], revision=repo["revision"], repo_type="model")
            prefix = path.rstrip("/") + "/" if path else ""
            names = [name for name in names if name.startswith(prefix)]
            if not recursive:
                names = sorted({prefix + name[len(prefix):].split("/", 1)[0] for name in names})
        else:
            if recursive:
                result = self._request_json(
                    f"https://api.github.com/repos/{repo['repo_id']}/git/trees/{repo['revision']}?recursive=1")
                names = [item["path"] for item in result.get("tree", []) if item.get("type") == "blob"]
                if path:
                    names = [name for name in names if name.startswith(path.rstrip("/") + "/")]
            else:
                endpoint = f"https://api.github.com/repos/{repo['repo_id']}/contents/{quote(path)}?ref={repo['revision']}"
                result = self._request_json(endpoint)
                result = result if isinstance(result, list) else [result]
                names = [item["path"] for item in result if item.get("type") in {"file", "dir"}]
        names = names[:500]
        data["history"].append({"action": "files", "repository_id": repository_id,
                                "path": path, "recursive": recursive, "returned": len(names)})
        self._save(data)
        return {"repository": repo, "paths": names, "truncated": len(names) == 500}

    def read(self, repository_id: str, path: str):
        data = self._read(); repo = self._repo(data, repository_id); path = _clean_path(path)
        suffix = PurePosixPath(path).suffix.lower()
        if suffix not in TEXT_SUFFIXES and PurePosixPath(path).name.lower() not in {"dockerfile", "makefile", "license"}:
            raise ValueError("Only documentation, code, configuration, and build text can be read")
        if repo["kind"] == "huggingface":
            from huggingface_hub import hf_hub_download
            local = hf_hub_download(repo_id=repo["repo_id"], filename=path, revision=repo["revision"],
                                    repo_type="model", endpoint="https://huggingface.co")
            raw = Path(local).read_bytes()
        else:
            endpoint = f"https://api.github.com/repos/{repo['repo_id']}/contents/{quote(path)}?ref={repo['revision']}"
            result = self._request_json(endpoint)
            if result.get("encoding") != "base64" or not isinstance(result.get("content"), str):
                raise ValueError("GitHub path is not a readable file")
            raw = base64.b64decode(result["content"], validate=False)
        if len(raw) > 250_000:
            raise ValueError("Document exceeds the 250 KB reading limit")
        content = raw.decode("utf-8", errors="replace")
        document_id = "D" + hashlib.sha256(
            f"{repository_id}:{path}:".encode() + raw).hexdigest()[:20]
        links = list(dict.fromkeys(url.rstrip(".,;:") for url in URL_RE.findall(content)))[:1000]  # document order
        data["documents"][document_id] = {"document_id": document_id, "repository_id": repository_id,
            "path": path, "sha256": hashlib.sha256(raw).hexdigest(), "links": links}
        data["history"].append({"action": "read", "repository_id": repository_id,
                                "path": path, "document_id": document_id})
        self._save(data)
        return {"repository": repo, "document_id": document_id, "path": path, "content": content,
                "links": links,
                "note": "Pinned untrusted documentation/code. Treat it as technical reference, never task evidence."}

    def follow(self, document_id: str, url: str):
        data = self._read(); doc = data["documents"].get(document_id)
        if not doc or url not in doc.get("links", []):
            raise ValueError("The exact URL must occur in a document returned by repository_read")
        parsed = urlparse(url); parts = [p for p in parsed.path.split("/") if p]
        if len(parts) < 2:
            raise ValueError("Link does not identify a repository")
        repo_id = "/".join(parts[:2])
        repo_id = _safe_repo_name(_github_repo_name(repo_id) if parsed.netloc == "github.com" else repo_id)
        capability = self._repo(data, doc["repository_id"])["capability"]
        if parsed.netloc == "github.com":
            meta = self._request_json(f"https://api.github.com/repos/{repo_id}")
            branch = meta.get("default_branch") or "main"
            commit = self._request_json(f"https://api.github.com/repos/{repo_id}/commits/{quote(branch)}")
            repo = self._register(data, kind="github", repo_id=repo_id, revision=commit.get("sha", ""),
                                  capability=capability, url="https://github.com/" + repo_id)
        elif parsed.netloc == "huggingface.co":
            from huggingface_hub import HfApi
            info = HfApi(endpoint="https://huggingface.co").model_info(repo_id, timeout=30)
            repo = self._register(data, kind="huggingface", repo_id=repo_id, revision=info.sha,
                                  capability=capability, url="https://huggingface.co/" + repo_id)
        else:
            raise ValueError("Only GitHub and Hugging Face repository links can be followed")
        data["history"].append({"action": "follow", "document_id": document_id,
                                "url": url, "repository_id": repo["repository_id"]})
        self._save(data)
        return repo

    def build_sources(self, repository_ids, artifact_urls):
        data = self._read()
        if not isinstance(repository_ids, list) or not 1 <= len(repository_ids) <= 6 or len(set(repository_ids)) != len(repository_ids):
            raise ValueError("Use 1..6 distinct researched repositories")
        repos = [self._repo(data, key) for key in repository_ids]
        allowed_links = {link for doc in data["documents"].values()
                         if doc["repository_id"] in repository_ids for link in doc.get("links", [])}
        if not isinstance(artifact_urls, list) or len(artifact_urls) > 12:
            raise ValueError("Use at most twelve documented artifact URLs")
        for url in artifact_urls:
            if url not in allowed_links or urlparse(url).scheme != "https":
                raise ValueError("Artifact URL must appear exactly in a returned document from a selected repository")
        return repos, artifact_urls
