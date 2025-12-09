"""
Gemeinsame Datenmodelle für das GraphRAG-System.

Dieses Modul definiert Pydantic-Modelle für Wissensgraphen-Entitäten,
Beziehungen, QA-Antworten und Bildbeschreibungen.
"""
from typing import Union, List, Dict, Any, Optional, Literal
from pydantic import BaseModel, Field


class GraphBase(BaseModel):
    """Basisklasse für Graph-Entitäten."""
    chunk_id: str
    entity_name: Optional[str] = None
    label: Optional[str] = None
    properties: Dict[str, Any] = Field(default_factory=dict)

class ExtractedRelation(GraphBase):
    """Extrahiertes Beziehungsmodell zwischen Entitäten."""
    entity: str = Field(..., description="Die Zielentität.")
    relation: str = Field(..., description="Der Typ der Beziehung von der aktuellen Entität zur Zielentität.")
    properties: Optional[Dict[str, Any]] = Field(default_factory=dict)

class ExtractedEntity(GraphBase):
    """Extrahiertes Entitätsmodell mit Beziehungen."""
    relations: List[ExtractedRelation] = Field(default_factory=list)

class ExtractionResult(BaseModel):
    """Ergebnis einer Entitätsextraktion."""
    objects: List[ExtractedEntity]

class Node(GraphBase):
    kind: Literal["node"] = "node"
    node_name: str

class Relationship(GraphBase):
    kind: Literal["relationship"] = "relationship"
    start: str
    type: str
    end: str

class Described(GraphBase):
    description: Optional[str] = None

class NamedEntity(Described):
    kind: Literal["named_entity"] = "named_entity"
    type: Optional[str] = None
    designation: Optional[str] = None

class TemporalLocation(GraphBase):
    kind: Literal["temporal_location"] = "temporal_location"
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    location: Optional[str] = None

class Personnel(NamedEntity):
    kind: Literal["personnel"] = "personnel"
    rank: Optional[str] = None
    role: Optional[str] = None
    service_number: Optional[str] = None
    status: Optional[str] = None

class LeadershipPrinciple(Described):
    kind: Literal["leadership_principle"] = "leadership_principle"
    category: Optional[str] = None
    related_zdv: Optional[str] = None

class PromotionRecord(GraphBase):
    kind: Literal["promotion"] = "promotion"
    person_id: str
    old_rank: str
    new_rank: str
    date: str
    conditions: Optional[str] = None
    notes: Optional[str] = None

class RecruitmentEvent(GraphBase):
    kind: Literal["recruitment"] = "recruitment"
    person_id: str
    entry_date: str
    entry_type: str
    branch: Optional[str] = None
    career_path: Optional[str] = None
    special_approvals: Optional[str] = None
    discharge_date: Optional[str] = None

class TrainingModule(Described):
    kind: Literal["training_module"] = "training_module"
    objective: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    participants: Optional[List[str]] = None
    trainer: Optional[str] = None
    method: Optional[str] = None
    assessment: Optional[str] = None

class AssessmentResult(GraphBase):
    kind: Literal["assessment_result"] = "assessment_result"
    person_id: str
    module: str
    date: str
    result: str
    remarks: Optional[str] = None

class UniformRecord(GraphBase):
    kind: Literal["uniform_record"] = "uniform_record"
    person_id: str
    uniform_type: str
    wear_dates: Optional[List[str]] = None
    occasions: Optional[List[str]] = None
    notes: Optional[str] = None

class AwardRecord(GraphBase):
    kind: Literal["award_record"] = "award_record"
    person_id: str
    award_type: str
    date_awarded: str
    reason: Optional[str] = None
    level: Optional[str] = None

class CommunityRule(Described):
    kind: Literal["community_rule"] = "community_rule"
    rule_type: str
    valid_for: Optional[List[str]] = None

class DailyScheduleEntry(GraphBase):
    kind: Literal["daily_schedule"] = "daily_schedule"
    unit_id: str
    date: str
    activity: str
    start_time: str
    end_time: str
    responsible_person: Optional[str] = None

class FormalDutyRecord(GraphBase):
    kind: Literal["formal_duty"] = "formal_duty"
    person_id: str
    date: str
    duty_type: str
    remarks: Optional[str] = None

class DisciplinaryRecord(GraphBase):
    kind: Literal["disciplinary_record"] = "disciplinary_record"
    person_id: str
    date: str
    incident: str
    action_taken: str
    remarks: Optional[str] = None

class EquipmentRecord(GraphBase):
    kind: Literal["equipment_record"] = "equipment_record"
    unit_id: str
    equipment_type: str
    serial_number: Optional[str] = None
    assignment_date: Optional[str] = None
    status: Optional[str] = None

class WeaponsProficiency(GraphBase):
    kind: Literal["weapons_proficiency"] = "weapons_proficiency"
    person_id: str
    weapon_type: str
    qualification_level: str
    date: str
    instructor: Optional[str] = None

class HealthRecord(GraphBase):
    kind: Literal["health_record"] = "health_record"
    person_id: str
    date: str
    event_type: str
    outcome: Optional[str] = None

class LegalReference(GraphBase):
    kind: Literal["legal_reference"] = "legal_reference"
    law_name: str
    article_or_section: Optional[str] = None
    summary: Optional[str] = None
    applies_to: Optional[List[str]] = None

class MilitaryUnitProperties(NamedEntity):
    kind: Literal["military_unit_properties"] = "military_unit_properties"
    country: str
    branch: str
    base: Optional[str] = None
    commander: Optional[str] = None
    size: Optional[str] = None
    personnel: Optional[List[str]] = None
    assigned_equipment: Optional[List[str]] = None
    tasks: Optional[List[str]] = None
    discipline_status: Optional[str] = None
    notes: Optional[str] = None

class MilitaryUnitNode(GraphBase):
    kind: Literal["military_unit"] = "military_unit"
    label: str = Field(default="MilitaryUnit")
    properties: MilitaryUnitProperties

class OperationProperties(NamedEntity, TemporalLocation):
    kind: Literal["operation_properties"] = "operation_properties"
    operation_type: Optional[str] = None
    outcome: Optional[str] = None
    participants: Optional[List[str]] = None

class OperationRelationship(GraphBase):
    kind: Literal["operation_relationship"] = "operation_relationship"
    start: str
    type: str = Field(default="CONDUCTED_OPERATION")
    end: str
    properties: OperationProperties

class CommandRelationship(GraphBase):
    kind: Literal["command_relationship"] = "command_relationship"
    start: str
    type: str = Field(default="COMMANDS")
    end: str
    properties: Dict[str, Any] = Field(default_factory=dict)

class AssignmentRelationship(GraphBase):
    kind: Literal["assignment_relationship"] = "assignment_relationship"
    start: str
    type: str = Field(default="ASSIGNED_TO")
    end: str
    properties: Dict[str, Any] = Field(default_factory=dict)

class Address(GraphBase):
    kind: Literal["address"] = "address"
    street: Optional[str] = None
    house_number: Optional[str] = None
    city: Optional[str] = None
    state: Optional[str] = None
    postal_code: Optional[str] = None
    country: Optional[str] = None
    coordinates: Optional[str] = None

class Contact(GraphBase):
    kind: Literal["contact"] = "contact"
    name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    fax: Optional[str] = None
    website: Optional[str] = None
    address: Optional[Address] = None
    organization: Optional[str] = None

class Period(GraphBase):
    kind: Literal["period"] = "period"
    start_date: Optional[str] = None
    end_date: Optional[str] = None

class Identifier(GraphBase):
    kind: Literal["identifier"] = "identifier"
    id_value: str
    id_type: Optional[str] = None
    assigned_by: Optional[str] = None

class Attachment(GraphBase):
    kind: Literal["attachment"] = "attachment"
    filename: str
    filetype: Optional[str] = None
    url: Optional[str] = None

class Person(GraphBase):
    kind: Literal["person"] = "person"
    gender: Optional[str] = None
    date_of_birth: Optional[str] = None
    date_of_death: Optional[str] = None
    contacts: Optional[List[Contact]] = None
    address: Optional[Address] = None
    identifiers: Optional[List[Identifier]] = None
    roles: Optional[List[str]] = None
    organization: Optional[str] = None
    notes: Optional[str] = None

class Organization(GraphBase):
    kind: Literal["organization"] = "organization"
    org_type: Optional[str] = None
    address: Optional[Address] = None
    contacts: Optional[List[Contact]] = None
    identifiers: Optional[List[Identifier]] = None
    parent_org: Optional[str] = None
    notes: Optional[str] = None

class Event(GraphBase):
    kind: Literal["event"] = "event"
    event_type: Optional[str] = None
    period: Optional[Period] = None
    location: Optional[Address] = None
    participants: Optional[List[Union[str, Person, Organization]]] = None
    attachments: Optional[List[Attachment]] = None

class GenericDocument(GraphBase):
    kind: Literal["generic_document"] = "generic_document"
    title: str
    doc_type: Optional[str] = None
    date: Optional[str] = None
    authors: Optional[List[str]] = None
    identifiers: Optional[List[Identifier]] = None
    related_events: Optional[List[str]] = None
    attachments: Optional[List[Attachment]] = None
    summary: Optional[str] = None

AllEntities = Union[
        Personnel, LeadershipPrinciple, PromotionRecord, RecruitmentEvent,
        TrainingModule, AssessmentResult, UniformRecord, AwardRecord,
        CommunityRule, DailyScheduleEntry, FormalDutyRecord, DisciplinaryRecord,
        EquipmentRecord, WeaponsProficiency, HealthRecord, LegalReference,
        MilitaryUnitProperties, MilitaryUnitNode, OperationProperties,
        OperationRelationship, CommandRelationship, AssignmentRelationship,
        Address, Contact, Period, Identifier, Attachment, Person, Organization,
        Event, GenericDocument, NamedEntity, TemporalLocation
    ]

class MasterDocument(BaseModel):
    objects: List[AllEntities]

class ExtractionResult(BaseModel):
    objects: List[ExtractedEntity]


class AnswerResult(BaseModel):
    """Modell für generierte Antworten."""
    content: str = Field(..., description="Die generierte Antwort vom Modell.")

class GradedAnswer(BaseModel):
    """Modell für bewertete Antworten."""
    binary_score: str = Field(..., pattern=r'^(yes|no)$')
    missing_aspects: List[str] = Field(default_factory=list)

class Object(BaseModel):
    """Modell für erkannte Objekte in Bildern."""
    name: str
    confidence: float
    attributes: str 

class ImageDescription(BaseModel):
    """Modell für Bildbeschreibungen."""
    summary: str
    objects: List[Object]
    scene: str
    text_content: Optional[str] = None
