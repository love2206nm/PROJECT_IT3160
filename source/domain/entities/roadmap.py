from typing import Optional, List
from pydantic import BaseModel, Field, ConfigDict


class RoadmapPhase(BaseModel):
    """
    Một giai đoạn trong lộ trình hành động chuyển đổi nghề nghiệp (30, 60, hoặc 90 ngày).
    """
    phase_name: str = Field(
        ...,
        description="Tên giai đoạn bằng tiếng Việt (VD: 'Giai đoạn 1: 30 ngày - Nền tảng phòng thủ', 'Giai đoạn 2: 60 ngày - Thực chiến chuyên sâu', 'Giai đoạn 3: 90 ngày - Hoàn thiện Portfolio')"
    )
    duration_days: int = Field(
        default=30,
        ge=1,
        description="Số ngày thực hiện giai đoạn này"
    )
    objective: str = Field(
        ...,
        description="Mục tiêu chiến lược trọng tâm của giai đoạn viết bằng tiếng Việt"
    )
    action_items: List[str] = Field(
        default_factory=list,
        description="Danh sách hành động cụ thể hàng tuần viết bằng tiếng Việt"
    )
    recommended_certifications: List[str] = Field(
        default_factory=list,
        description="Danh sách chứng chỉ quốc tế uy tín phù hợp với vai trò mục tiêu (giữ nguyên tên chuẩn quốc tế)"
    )
    target_skills: List[str] = Field(
        default_factory=list,
        description="Các kỹ năng phòng thủ AI trọng tâm trong giai đoạn này"
    )
    practical_projects: List[str] = Field(
        default_factory=list,
        description="Mô tả các dự án thực chiến xây dựng Portfolio viết bằng tiếng Việt"
    )

    model_config = ConfigDict(
        populate_by_name=True,
        validate_assignment=True,
        extra="ignore"
    )


class CopilotRoadmap(BaseModel):
    """
    Báo cáo cố vấn nghề nghiệp toàn diện và lộ trình hành động cá nhân hóa do LLM Copilot Agent sinh ra.
    """
    target_role: str = Field(
        ...,
        description="Safe transition target career role"
    )
    target_soc_code: Optional[str] = Field(
        default=None,
        description="O*NET SOC occupational classification code for the target role"
    )
    executive_summary: str = Field(
        ...,
        description="Bản tóm tắt chiến lược định hướng nghề nghiệp bằng tiếng Việt, giải thích lý do an toàn trước AI"
    )
    phases: List[RoadmapPhase] = Field(
        default_factory=list,
        description="Các mốc lộ trình 30, 60, 90 ngày viết bằng tiếng Việt"
    )
    defense_skills_breakdown: List[str] = Field(
        default_factory=list,
        description="Các năng lực phòng thủ AI cốt lõi được bồi đắp qua lộ trình"
    )
    mermaid_chart: str = Field(
        default="",
        description="Cú pháp Mermaid flowchart/gantt hợp lệ (dùng nhãn tiếng Việt không chứa ký tự đặc biệt làm lỗi syntax)"
    )
    estimated_completion_months: int = Field(
        default=3,
        ge=1,
        description="Thời gian ước tính hoàn thành lộ trình (tháng)"
    )
    disclaimer: str = Field(
        default="Lộ trình này được xây dựng dựa trên chuẩn dữ liệu O*NET và phân tích AI. Kết quả thực tế phụ thuộc vào quá trình thực hành của ứng viên và biến động thị trường lao động.",
        description="Lưu ý khuyến nghị cố vấn bằng tiếng Việt"
    )

    model_config = ConfigDict(
        populate_by_name=True,
        validate_assignment=True,
        extra="ignore"
    )
