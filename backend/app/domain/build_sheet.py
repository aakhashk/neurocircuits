"""The build sheet (SPEC 11.2, 17.2, 17.4): what the user builds and what they should read on the bench.

Issued once per decided design as the payload of ``BuildSheetIssued``. Every field has a default so a
partial sheet (e.g. the probe map alone, before M1's drawing exists) still folds; the protocol fills
everything it can. ``probe_map`` strings are used verbatim in probe instructions and the report.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

from app.domain.design import ComponentKind, Design, MeasurementName, Stimulus

#: unit shown next to each component kind on the sheet
COMPONENT_UNITS: dict[str, str] = {"R": "ohm", "C": "F", "D": ""}


class ComponentRow(BaseModel):
    """One line of the component table: ideal (design equations) vs kit (rounded) vs actual (placed/measured)."""

    ref: str = Field(description='netlist element name, e.g. "R_bpf2_R1"')
    kind: ComponentKind
    stage: str
    role: str
    ideal: float | None = Field(default=None, description="value the design equations asked for")
    kit: float = Field(ge=0, description="nearest kit value, the one on the sheet")
    actual: float | None = Field(default=None, description="value the user reports placing/measuring, if any")
    unit: str = ""
    model: str | None = Field(default=None, description="SPICE model for diodes")

    @model_validator(mode="after")
    def _unit_default(self) -> ComponentRow:
        if not self.unit:
            self.unit = COMPONENT_UNITS.get(self.kind, "")
        return self


class BuildSheetStage(BaseModel):
    stage_id: str
    template: str
    params: dict[str, float] = Field(default_factory=dict, description="ideal params")
    actual: dict[str, float] = Field(default_factory=dict, description="params recomputed from kit values")
    components: list[ComponentRow] = Field(default_factory=list)
    out_node: str = ""

    @model_validator(mode="after")
    def _out_node_default(self) -> BuildSheetStage:
        if not self.out_node:
            self.out_node = f"{self.stage_id}_out"
        return self


class ExpectedReading(BaseModel):
    """One acceptance probe with its tolerance band (SPEC 12.1): ``lo``/``hi`` come from a short Monte Carlo."""

    name: MeasurementName
    node: str | None = None
    stimulus: Stimulus | None = Field(default=None, description="None = DC / operating point")
    mean: float
    sigma: float = Field(ge=0)
    lo: float
    hi: float
    unit: str = "V"
    probe_key: str | None = Field(default=None, description='e.g. "bpf1_out@2000Hz/max"')

    @model_validator(mode="after")
    def _band_ordered(self) -> ExpectedReading:
        if self.lo > self.hi:
            raise ValueError("expected reading band must have lo <= hi")
        return self


class BuildSheet(BaseModel):
    design_id: str | None = None
    topology_label: str = ""
    stages: list[BuildSheetStage] = Field(default_factory=list, description="component rows per stage, in order")
    probe_map: dict[str, str] = Field(
        default_factory=dict, description='node -> pin hint, e.g. "bpf3_out": "U2 pin 7 (MCP6004 output C)"'
    )
    expected: list[ExpectedReading] = Field(default_factory=list, description="acceptance probes with bands")
    schematic_path: str | None = Field(default=None, description="artifact path of the schemdraw SVG")
    opamp_count: int = Field(default=0, ge=0)
    model_used: str = Field(default="", description='op-amp SPICE model, e.g. "OPAMP_BEHAV GBW=1e6"')
    notes: str = ""

    @property
    def rows(self) -> list[ComponentRow]:
        """Every component row, stage by stage."""
        return [row for stage in self.stages for row in stage.components]

    def pin_hint(self, node: str) -> str:
        """The physical location text for ``node`` (the node name itself when the sheet has none)."""
        return self.probe_map.get(node, node)

    @classmethod
    def from_design(
        cls,
        design: Design,
        probe_map: dict[str, str] | None = None,
        expected: list[ExpectedReading] | None = None,
        schematic_path: str | None = None,
        model_used: str = "",
    ) -> BuildSheet:
        """Component rows and counts from a (solved) design; predictions and the drawing are passed in."""
        stages = [
            BuildSheetStage(
                stage_id=s.stage_id,
                template=s.template,
                params=dict(s.params),
                actual=dict(s.actual),
                components=[
                    ComponentRow(
                        ref=c.ref, kind=c.kind, stage=c.stage, role=c.role, ideal=c.ideal_value, kit=c.value, model=c.model
                    )
                    for c in s.components
                ],
            )
            for s in design.stages
        ]
        return cls(
            design_id=design.id,
            topology_label=design.topology_label,
            stages=stages,
            probe_map=dict(probe_map or {}),
            expected=list(expected or []),
            schematic_path=schematic_path,
            opamp_count=design.opamp_count,
            model_used=model_used,
        )
