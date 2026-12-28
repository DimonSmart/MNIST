import argparse, json, html, pathlib, subprocess
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT,TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, KeepTogether, Table, TableStyle, HRFlowable
from PIL import Image as PILImage

parser=argparse.ArgumentParser(description="Render the illustrated Russian MNIST book as A4 PDF")
parser.add_argument("output", type=pathlib.Path)
parser.add_argument("--markdown", type=pathlib.Path, default=pathlib.Path(__file__).with_name("mnist-neural-graph.md"))
args=parser.parse_args()
book=args.markdown.resolve().parent
output=args.output.resolve()
fonts=pathlib.Path('/usr/share/fonts/truetype/dejavu')
for name,file in [('Text','DejaVuSerif.ttf'),('TextBold','DejaVuSerif-Bold.ttf'),('TextItalic','DejaVuSerif-Italic.ttf'),('TextBoldItalic','DejaVuSerif-BoldItalic.ttf'),('Sans','DejaVuSans.ttf'),('SansBold','DejaVuSans-Bold.ttf'),('SansItalic','DejaVuSans-Oblique.ttf')]:
 pdfmetrics.registerFont(TTFont(name,str(fonts/file)))
pdfmetrics.registerFontFamily('Text',normal='Text',bold='TextBold',italic='TextItalic',boldItalic='TextBoldItalic')
pdfmetrics.registerFontFamily('Sans',normal='Sans',bold='SansBold',italic='SansItalic',boldItalic='SansBold')
navy=colors.HexColor('#213b56'); teal=colors.HexColor('#148b8b'); gray=colors.HexColor('#506579'); ink=colors.HexColor('#202d38')
st={}
st['body']=ParagraphStyle('Body',fontName='Text',fontSize=10.6,leading=15.3,textColor=ink,spaceAfter=7.4,allowWidows=0,allowOrphans=0)
st['title']=ParagraphStyle('Title',fontName='SansBold',fontSize=28,leading=32,textColor=navy,spaceAfter=8,keepWithNext=True)
st['subtitle']=ParagraphStyle('Subtitle',fontName='Sans',fontSize=15.6,leading=20,textColor=teal,spaceAfter=14,keepWithNext=True)
st['h']=ParagraphStyle('H',fontName='SansBold',fontSize=13.7,leading=18,textColor=navy,spaceBefore=13,spaceAfter=6,keepWithNext=True)
st['caption']=ParagraphStyle('Caption',fontName='Sans',fontSize=8.3,leading=11.2,textColor=gray,spaceAfter=9,alignment=TA_CENTER)
st['quote']=ParagraphStyle('Quote',fontName='Sans',fontSize=9.3,leading=13,textColor=gray,leftIndent=10,rightIndent=10,spaceBefore=6,spaceAfter=10,backColor=colors.HexColor('#f2f7f8'),borderPadding=6)
st['bullet']=ParagraphStyle('Bullet',parent=st['body'],leftIndent=16,firstLineIndent=-12,spaceAfter=3.5)
st['ref']=ParagraphStyle('Ref',parent=st['body'],fontSize=8.9,leading=12,leftIndent=14,firstLineIndent=-12,spaceAfter=4)
st['table']=ParagraphStyle('Cell',fontName='Sans',fontSize=7.7,leading=10.1,textColor=ink)
st['tablehead']=ParagraphStyle('CellHead',fontName='SansBold',fontSize=7.7,leading=10.1,textColor=navy)
st['formula']=ParagraphStyle('Formula',parent=st['body'],fontSize=13,leading=19,alignment=TA_CENTER,spaceBefore=5,spaceAfter=9)

def esc(v): return html.escape(str(v),quote=True)
def inlines(xs):
 result=[]
 for x in xs:
  t=x['t']; c=x.get('c')
  if t=='Str':result.append(esc(c))
  elif t in ('Space','SoftBreak'):result.append(' ')
  elif t=='LineBreak':result.append('<br/>')
  elif t in ('Emph','Strong'):result.append(('<i>' if t=='Emph' else '<b>')+inlines(c)+('</i>' if t=='Emph' else '</b>'))
  elif t=='Link':
   result.append('<link color="#226c8f" href="'+esc(c[2][0])+'">'+inlines(c[1])+'</link>')
  elif t=='Code':result.append('<font name="Sans">'+esc(c[1])+'</font>')
  elif t=='Math':
   if c[1] != r'y=f\left(b+\sum_{i=1}^{k}w_i x_i\right).': raise ValueError(f'Unsupported math: {c[1]}')
   result.append('y = f(b + Σ w<sub>i</sub> x<sub>i</sub>)')
  elif t=='Quoted':result.append('«'+inlines(c[1])+'»')
  else:raise ValueError(f'Unsupported inline {t}')
 return ''.join(result)

doc=SimpleDocTemplate(str(output),pagesize=A4,leftMargin=48,rightMargin=48,topMargin=43,bottomMargin=45,title='Нейросеть без этажей',author='MNIST: эксперимент',subject='Эволюция разреженных нейронных графов')
W=A4[0]-96; story=[]; images=0
blocks=json.loads(subprocess.check_output(['pandoc', str(args.markdown), '-t', 'json']))['blocks']
def table(c):
 columns=c[2]; n=len(columns)
 rows=[]
 def add(row,header):
  cells=[]
  for cell in row[1]:
   value=' '.join(inlines(b['c']) for b in cell[4] if b['t'] in ('Plain','Para'))
   cells.append(Paragraph(value or ' ',st['tablehead' if header else 'table']))
  rows.append(cells)
 for row in c[3][1]:add(row,True)
 hk=len(rows)
 for body in c[4]:
  for row in body[2]+body[3]:add(row,False)
 for row in c[5][1]:add(row,False)
 if n==8:weights=[.15,.18,.12,.11,.11,.11,.11,.11]
 elif n==2:weights=[.69,.31]
 else:weights=[1/n]*n
 tbl=Table(rows,colWidths=[W*x/sum(weights) for x in weights],repeatRows=hk,hAlign='LEFT')
 tbl.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,hk-1),colors.HexColor('#e9f2f6')),('VALIGN',(0,0),(-1,-1),'TOP'),
   ('LEFTPADDING',(0,0),(-1,-1),4),('RIGHTPADDING',(0,0),(-1,-1),4),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),
   ('LINEBELOW',(0,0),(-1,-1),.35,colors.HexColor('#dce5ed')),('ROWBACKGROUNDS',(0,hk),(-1,-1),[colors.white,colors.HexColor('#f7f9fb')])]))
 return tbl
for b in blocks:
 t=b['t'];c=b['c'] if 'c' in b else None
 if t=='Header':
  level=c[0];story.append(Paragraph(inlines(c[2]),st['title' if level==1 else 'subtitle' if level==2 else 'h']))
 elif t in ('Para','Plain'):
  style=st['formula'] if len(c)==1 and c[0]['t']=='Math' else st['body']
  story.append(Paragraph(inlines(c),style))
 elif t=='Figure':
  im=next(x for v in c[2] for x in v['c'] if x['t']=='Image')
  path=book/im['c'][2][0]; caption=inlines(im['c'][1]); width,height=PILImage.open(path).size
  scale=min(W/width,370/height); pic=Image(str(path),width=width*scale,height=height*scale,hAlign='CENTER')
  story.append(KeepTogether([Spacer(1,5),pic,Spacer(1,3),Paragraph(caption,st['caption'])]));images+=1
 elif t=='Table':
  story.extend([Spacer(1,3),table(c),Spacer(1,7)])
 elif t=='BlockQuote':
  story.append(Paragraph('<br/>'.join(inlines(q['c']) for q in c),st['quote']))
 elif t=='BulletList':
  for item in c:
   story.append(Paragraph('•  '+' '.join(inlines(q['c']) for q in item),st['bullet']))
 elif t=='OrderedList':
  for i,item in enumerate(c[1],1):
   story.append(Paragraph(f'{i}.  '+' '.join(inlines(q['c']) for q in item),st['ref']))
 elif t=='HorizontalRule':
  story.append(HRFlowable(width='100%',color=colors.HexColor('#dce5ed'),thickness=.5,spaceBefore=5,spaceAfter=5))
 else:raise ValueError(t)

def footer(canvas,document):
 canvas.saveState();w,h=A4
 canvas.setStrokeColor(colors.HexColor('#dce5ed'));canvas.line(48,34,w-48,34)
 canvas.setFont('Sans',7.4);canvas.setFillColor(gray); canvas.drawString(48,22,'НЕЙРОСЕТЬ БЕЗ ЭТАЖЕЙ   /   MNIST')
 canvas.setFont('SansBold',8);canvas.drawRightString(w-48,22,str(document.page));canvas.restoreState()
doc.build(story,onFirstPage=footer,onLaterPages=footer)
print(f'Rendered {images} illustrations: {output}')
