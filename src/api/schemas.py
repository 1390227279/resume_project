from typing import Literal, List

from pydantic import BaseModel, Field, field_validator

# ==========================================
# 1. 前端输入请求模型
# ==========================================
class TaskSubmitRequest(BaseModel):
    jd_text: str = Field(..., description="HR 输入的岗位需求 (JD)")
    target_count: int = Field(5, description="最终展示人数", ge=1, le=25)

    @field_validator("jd_text")
    @classmethod
    def validate_jd_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("岗位需求不能为空")
        return value

# ==========================================
# 2. 客观简历特征模型 (S2 DeepSeek-VL 输出规范)
# ==========================================
class BasicsModel(BaseModel):
    name: str = Field(default="")
    label: str = Field(default="")
    email: str = Field(default="")
    phone: str = Field(default="")

class WorkModel(BaseModel):
    name: str = Field(default="")
    position: str = Field(default="")
    startDate: str = Field(default="")
    endDate: str = Field(default="")
    summary: str = Field(default="")

class EducationModel(BaseModel):
    institution: str = Field(default="")
    area: str = Field(default="")
    studyType: str = Field(default="")
    startDate: str = Field(default="")
    endDate: str = Field(default="")

class SkillModel(BaseModel):
    name: str = Field(default="")
    keywords: List[str] = Field(default_factory=list)

class ProjectModel(BaseModel):
    name: str = ""
    description: str = ""
    startDate: str = ""
    endDate: str = ""
    keywords: List[str] = Field(default_factory=list)

class ParsedResumeSchema(BaseModel):
    basics: BasicsModel = Field(default_factory=BasicsModel)
    work: List[WorkModel] = Field(default_factory=list)
    education: List[EducationModel] = Field(default_factory=list)
    skills: List[SkillModel] = Field(default_factory=list)
    projects: List[ProjectModel] = Field(default_factory=list)

# ==========================================
# 3. 主观逻辑评估模型 (S3 Qwen 输出规范)
# ==========================================
class RadarDimensions(BaseModel):
    technical: int = Field(default=0, ge=0, le=100)
    experience: int = Field(default=0, ge=0, le=100)
    education: int = Field(default=0, ge=0, le=100)
    communication: int = Field(default=0, ge=0, le=100)
    leadership: int = Field(default=0, ge=0, le=100)
    stability: int = Field(default=0, ge=0, le=100)

class AIEvaluationSchema(BaseModel):
    overall_score: int = Field(default=0, description="综合得分", ge=0, le=100)
    radar_dimensions: RadarDimensions = Field(default_factory=RadarDimensions)
    pros: List[str] = Field(default_factory=list)
    cons: List[str] = Field(default_factory=list)
    advice: str = Field(default="")

# ==========================================
# 4. 前端输出响应模型
# ==========================================
class CandidateData(BaseModel):
    resume_id: str
    source_filename: str
    source_relative_path: str = ""
    source_archive: str | None = None
    media_type: str = "application/pdf"
    parse_source: Literal["deepseek_direct_json", "qwen_fallback"]
    ai_evaluation: AIEvaluationSchema
    parsed_resume: ParsedResumeSchema
    rank: int = 0
    scoring_source: Literal["lora", "base_fallback"] = "lora"
    extraction_source: str = ""
    fallback_reason: str = ""
