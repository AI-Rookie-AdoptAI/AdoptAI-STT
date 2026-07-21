from llm.notice_generator import generate_all_notices

slots = {
    "breed": "믹스견",
    "sex": "수컷",
    "age": "3세",
    "weight": "5kg",
    "personality": "사람을 잘 따름",
    "rescue_region": "대현동",
}

notices = generate_all_notices(slots)

for platform, notice in notices.items():
    print(f"=== {platform} ===")
    print(notice)
    print()
