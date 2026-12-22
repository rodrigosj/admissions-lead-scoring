"""Column names of the raw contact log and the program catalog.

The raw log has one row per contact (a call or an activity) with a student.
Two columns exist only to build the target and must never reach the features:
``enrollment_id`` and ``enrolled_program`` (see ``TARGET_ONLY_COLUMNS``).
"""

STUDENT = "student_id"
DATE = "event_date"
GRAD_YEAR = "grad_year"
SOURCE = "source"
SCHOOL = "school_id"
CONTACT_TYPE = "contact_type"  # CALL | ACTIVITY
ACTIVITY = "activity_name"
CALL_OUTCOME = "call_outcome"  # REACHED | NO_ANSWER | WRONG_NUMBER
PROGRAM_CHOICES = ["program_choice_1", "program_choice_2", "program_choice_3"]
UNIVERSITY_CHOICES = ["university_choice_1", "university_choice_2"]
ABROAD = "abroad_choice"
ENROLLMENT_ID = "enrollment_id"  # "<entry year>-<seq>", only for students who enrolled
ENROLLED_PROGRAM = "enrolled_program"

RAW_COLUMNS = [
    STUDENT,
    DATE,
    GRAD_YEAR,
    SOURCE,
    SCHOOL,
    CONTACT_TYPE,
    ACTIVITY,
    CALL_OUTCOME,
    *PROGRAM_CHOICES,
    *UNIVERSITY_CHOICES,
    ABROAD,
    ENROLLMENT_ID,
    ENROLLED_PROGRAM,
]
TARGET_ONLY_COLUMNS = [ENROLLMENT_ID, ENROLLED_PROGRAM]

# program catalog
PROGRAM = "program"
FACULTY = "faculty"
ACTIVE = "active"  # "Y" if currently offered

HOME_UNIVERSITY = "HOME UNIVERSITY"  # the university that runs the call campaign
