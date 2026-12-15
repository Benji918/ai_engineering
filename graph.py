from typing import TypedDict

class Essay(TypedDict):
    title: str
    content: str | None
    score: float | None


essay = Essay(title="My Essay", content="This is the content of my essay.", score=8.5)
print(essay)