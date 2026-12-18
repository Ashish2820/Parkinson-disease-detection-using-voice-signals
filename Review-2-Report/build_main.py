# -*- coding: utf-8 -*-
"""Runs all content_part*.py in order (each appends to the shared `doc`
object left in its namespace by content.py) and saves the final .docx."""
import os
import runpy

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "NEUROVOICE_Review2_Report_22MIS0190.docx")

ns = {}
ns = runpy.run_path(os.path.join(HERE, "content.py"), init_globals=ns)
for part in ["content_part2.py", "content_part3.py", "content_part4.py",
             "content_part5.py", "content_part6.py", "content_part7.py",
             "content_part8.py", "content_part9.py", "content_part9b.py",
             "content_part10.py", "content_part11.py"]:
    ns = runpy.run_path(os.path.join(HERE, part), init_globals=ns)

doc = ns["doc"]
doc.save(OUT)
print("SAVED:", OUT)
print("Total paragraphs:", len(doc.paragraphs))
