import json

from pathlib import Path

from pydantic import BaseModel


def print_json(value) -> None:

    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")

    elif isinstance(value, list):
        value = [
            item.model_dump(mode="json")
            if isinstance(item, BaseModel)
            else item
            for item in value
        ]

    print(
        json.dumps(
            value,
            ensure_ascii=True,
            indent=2
        )
    )


def save_result(
    result: BaseModel,
    path: Path,
    overwrite: bool = False
) -> Path:

    content = result.model_dump_json(indent=2)

    path = path.resolve()

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open(
        "w" if overwrite else "x",
        encoding="utf-8",
        newline="\n"
    ) as file:

        file.write(content)
        file.write("\n")

    return path
