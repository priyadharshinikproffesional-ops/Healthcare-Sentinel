def check_bed_alert(row):
    available_beds = int(row["available_beds"])
    required_beds = int(row["required_beds"])

    shortage = max(0, required_beds - available_beds)

    if shortage > 0:
        return {
            "active": True,
            "severity": "CRITICAL",
            "title": "BED CAPACITY ALERT",
            "message": f"{shortage} additional bed(s) may be required.",
            "available_beds": available_beds,
            "required_beds": required_beds,
            "shortage": shortage,
            "action": "Review bed allocation and available capacity."
        }

    return {
        "active": False,
        "severity": "NORMAL",
        "title": "BED CAPACITY NORMAL",
        "message": "Available bed capacity is sufficient.",
        "available_beds": available_beds,
        "required_beds": required_beds,
        "shortage": 0,
        "action": "No immediate action required."
    }