import argparse, csv, re, zipfile, io, time
from pathlib import Path
import fitz
import requests
from bs4 import BeautifulSoup

CODES = 'ENGL 1101,ENGL 1111,CMNS 1161,CMNS 1291,CMNS 2171,CMNS 2291,CMNS 3241,CMNS 3251,CMNS 4241,PSYC 1111,PSYC 1211,PSYC 3611,SOCI 1111,SOCI 1211,ORGB 2811,ECON 1901,ECON 1951,ECON 2331,BBUS 3671,ENTR 4751'.split(',')
FIELDS = ['course_code','title','category','source_type','source','description','learning_outcomes','topics','status']
def section(text, start, end):
    m = re.search(r'(?im)^\s*(?:'+start+r')\s*\n', text)
    if not m: return ''
    tail=text[m.end():]; stop=re.search(r'(?im)^\s*(?:'+end+r')\s*\n',tail)
    return re.sub(r'\s+',' ',tail[:stop.start()] if stop else tail).strip()
def comp_rows(path):
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            if not name.lower().endswith('.pdf'): continue
            code=re.search(r'COMP\s*(\d{4})',name,re.I)
            if not code: continue
            with fitz.open(stream=z.read(name),filetype='pdf') as doc:
                t='\n'.join(p.get_text(sort=True) for p in doc)
            title=re.search(r'COMP\s*\d{4}[^\n]*\n\s*([^\n]+)',t)
            yield dict(course_code='COMP '+code[1],title=title[1].strip() if title else '',category='computing',source_type='historical_campus_outline',source=name,description=section(t,'Calendar Description','Credits/Hours|Educational Objectives/Outcomes'),learning_outcomes=section(t,'Educational Objectives/Outcomes|Learning Outcomes','Prerequisites|Co-Requisites|Recommended Requisites|Texts/Materials'),topics=section(t,'Course Topics','Institutional Learning Outcomes|Methods for Prior Learning Assessment|Prior Learning Assessment|Additional Information'),status='extracted_review_required')
def elective_rows():
    for code in CODES:
        url='https://olreg.tru.ca/search/publicCourseSearchDetails.do?courseCode='+code.replace(' ','+')+'&method=loadByCode'
        row=dict(course_code=code,category='candidate_general_elective',source_type='official_open_learning_page',source=url,status='fetch_failed')
        try:
            r=requests.get(url,timeout=25); r.raise_for_status(); soup=BeautifulSoup(r.text,'html.parser')
            h=soup.find('h1'); title=h.get_text(' ',strip=True) if h else ''
            if code not in title: raise ValueError('Course identity not confirmed')
            main=soup.find('main') or soup; t=main.get_text('\n',strip=True)
            row.update(title=title,description=section(t,'Course Description|Description','Course Objectives|Learning Outcomes|Course Topics|Prerequisites|Recommended Requisites|Course Details'),learning_outcomes=section(t,'Learning Outcomes|Course Objectives|Objectives','Course Topics|Course Content|Prerequisites|Required Text|Course Materials|Assessment|Evaluation'),topics=section(t,'Course Topics|Course Content','Prerequisites|Required Text|Course Materials|Assessment|Evaluation'))
            row['status']='extracted_review_required' if row['learning_outcomes'] or row['description'] or row['topics'] else 'manual_review_required'
        except Exception as e: print(code, e)
        print(code,row['status']); yield row; time.sleep(1)
def main():
    p=argparse.ArgumentParser(); p.add_argument('--zip',default='Course_Outlines.zip'); p.add_argument('--output',default='tru_curriculum.csv'); p.add_argument('--offline',action='store_true'); a=p.parse_args()
    rows=list(comp_rows(a.zip));
    if not a.offline: rows.extend(elective_rows())
    with open(a.output,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    print(f'Saved {len(rows)} rows to {a.output}')
if __name__=='__main__': main()
