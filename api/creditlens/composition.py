"""Wiring: the only place that knows every concrete class."""

from __future__ import annotations

from dataclasses import dataclass

from creditlens.application.decisioning import DecisionService
from creditlens.application.ports import NoticeWriter
from creditlens.config import Settings
from creditlens.infrastructure import training
from creditlens.infrastructure.notices import OpenAICompatNoticeWriter, TemplateNoticeWriter
from creditlens.infrastructure.pg import PgModelProvider, PgStore


@dataclass
class Container:
    settings: Settings
    store: PgStore
    provider: PgModelProvider
    service: DecisionService

    def close(self) -> None:
        self.store.close()


def build_notice_writer(settings: Settings) -> NoticeWriter:
    if settings.notice_writer == "openai" and settings.llm_api_key:
        return OpenAICompatNoticeWriter(settings.llm_base_url, settings.llm_api_key, settings.llm_model)
    return TemplateNoticeWriter()


def build(settings: Settings, *, bootstrap: bool = True) -> Container:
    store = PgStore(settings.database_url)
    if bootstrap and settings.model_path.exists():
        store.bootstrap(training.load_all(settings.model_path))
    provider = PgModelProvider(store, settings.registry_ttl_seconds)
    service = DecisionService(provider, store, build_notice_writer(settings))
    return Container(settings, store, provider, service)
