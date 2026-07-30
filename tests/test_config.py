from config import PROJECT_ROOT, settings


def test_default_paths_point_to_project_catalogue() -> None:
    assert settings.data_dir == PROJECT_ROOT / "data"
    assert settings.structured_data_dir.is_dir()
    assert settings.knowledge_base_dir.is_dir()
