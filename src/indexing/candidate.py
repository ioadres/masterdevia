from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class Candidate:
    id: int
    first_name: str
    last_name: str
    short_description: str
    location: str
    experiences: list[str] = field(default_factory=list)
    studies: list[str] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    extras: list[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)

    def to_document(self) -> str:
        sections = [
            f"{self.short_description}",
            f"Location: {self.location}",
            f"Skills: {', '.join(self.skills)}" if self.skills else "",
            f"Experience: {'; '.join(self.experiences)}" if self.experiences else "",
            f"Studies: {'; '.join(self.studies)}" if self.studies else "",
            f"Extras: {'; '.join(self.extras)}" if self.extras else "",
        ]
        return "\n".join(s for s in sections if s)


