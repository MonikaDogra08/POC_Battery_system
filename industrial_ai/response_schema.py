#It will define the exact structure of the LLM's response so that the model produces predictable, validated output rather than unrestricted text.


from typing import List, Literal
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Literal, Optional


class EvidenceItem(BaseModel):
    """A factual statement linked to a field in the ML report."""

    model_config = ConfigDict(extra="forbid")

    report_field: str = Field(
        description="Exact field path from the ML report supporting this statement."
    )

    observation: str = Field(
        description="A concise explanation of what the report field indicates."
    )



class BatteryExplanation(BaseModel):
    """Question-aware, evidence-grounded battery explanation."""

    model_config = ConfigDict(extra="forbid")

    battery_id: Optional[str] = None

    cycle: Optional[int] = None

    answer: str = Field(
        min_length=1,
        description="Direct, conversational answer to the user's actual question."
    )

    key_observations: List[str] = Field(
        default_factory=list,
        description="Relevant battery-specific observations supported by evidence."
    )

    evidence: List[EvidenceItem] = Field(
        default_factory=list,
        description="Exact original report fields supporting battery-specific claims."
    )

    recommended_actions: List[str] = Field(
        default_factory=list,
        description="Relevant investigation steps supported by available information."
    )

    limitations: List[str] = Field(default_factory=list)

    status: Literal["success","insufficient_evidence","out_of_scope",]= Field(
        description="Whether a meaningful answer can be provided."
    )

    predictions: Optional[dict] = None
