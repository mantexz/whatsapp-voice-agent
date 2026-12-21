from PIL import Image, ImageDraw, ImageFont

W, H = 2400, 1500
im = Image.new("RGB", (W, H), "#f4f7fb")
d = ImageDraw.Draw(im)
font_path = "C:/Windows/Fonts/segoeui.ttf"
bold_path = "C:/Windows/Fonts/segoeuib.ttf"
font = ImageFont.truetype(font_path, 23)
small = ImageFont.truetype(font_path, 19)
bold = ImageFont.truetype(bold_path, 25)
title = ImageFont.truetype(bold_path, 45)
subtitle = ImageFont.truetype(font_path, 22)

navy, blue, teal, amber, purple = "#183153", "#dcecff", "#dcf5f0", "#fff0d5", "#eee6ff"
ink, muted, line = "#183153", "#53677e", "#72869b"

def rounded(box, fill, outline="#b8c7d7", radius=18, width=2):
    d.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)

def label(x, y, text, f=font, fill=ink, anchor="mm"):
    d.text((x, y), text, font=f, fill=fill, anchor=anchor)

def node(box, heading, lines, fill=blue, heading_color=navy):
    rounded(box, fill)
    x1, y1, x2, y2 = box
    label((x1+x2)//2, y1+28, heading, bold, heading_color)
    for i, s in enumerate(lines):
        label((x1+x2)//2, y1+65+i*27, s, small, muted)

def arrow(points, color=line, width=4, head=12):
    d.line(points, fill=color, width=width, joint="curve")
    x0,y0=points[-2]; x1,y1=points[-1]
    import math
    a=math.atan2(y1-y0,x1-x0)
    p1=(x1-head*math.cos(a-0.55),y1-head*math.sin(a-0.55))
    p2=(x1-head*math.cos(a+0.55),y1-head*math.sin(a+0.55))
    d.polygon([(x1,y1),p1,p2],fill=color)

label(80, 55, "Voice Shop Agent | System Architecture", title, navy, anchor="la")
label(82, 105, "WhatsApp calling · local speech models · Groq reasoning · deterministic business tools", subtitle, muted, anchor="la")

# Main runtime pipeline
rounded((55,145,2345,745), "#ffffff", "#d4deea", 24)
label(85,178,"LIVE CALL RUNTIME",bold,navy,"la")
node((100,245,380,365),"Caller + Meta",["WhatsApp Calling API","audio + call webhooks"],blue)
node((480,245,760,365),"Caddy + FastAPI",["HTTPS proxy · webhook","HMAC · call capacity"],blue)
node((860,245,1140,365),"WebRTC transport",["Pipecat SmallWebRTC","audio input / output"],blue)
node((1240,245,1520,365),"Speech input",["Silero VAD","Faster-Whisper · CPU int8"],teal)
node((1620,245,1900,365),"Groq LLM",["gpt-oss-20b","context + tool selection"],purple)
node((2000,245,2280,365),"Piper TTS",["Local ONNX · CPU","spoken response"],teal)
for a,b in [((380,305),(480,305)),((760,305),(860,305)),((1140,305),(1240,305)),((1520,305),(1620,305)),((1900,305),(2000,305))]: arrow([a,b])
arrow([(2140,365),(2140,420),(1000,420),(1000,365)],color="#278c81",width=3)
label(1565,420,"generated voice returns over WebRTC",small,"#278c81")
node((900,495,1330,635),"Turn + conversation context",["user / assistant aggregators","interruptions · latency metrics"],"#edf3f9")
arrow([(1380,365),(1380,455),(1115,455),(1115,495)],color=line,width=3)
arrow([(1115,495),(1115,455),(1760,455),(1760,365)],color=line,width=3)
node((1700,495,2220,635),"13 business / order tools",["deterministic totals · policy checks","product · hours · delivery · status"],amber)
arrow([(1760,365),(1760,495)],color="#bc8b37",width=3)

# Configuration and persistence
rounded((55,790,2345,1135),"#ffffff","#d4deea",24)
label(85,822,"BUSINESS DATA AND PERSISTENCE",bold,navy,"la")
node((115,890,555,1035),"YAML configuration",["active persona · voice · scripts","business catalog · policies · FAQ"],blue)
node((750,890,1190,1035),"Python domain logic",["order_parser.py","business_tools.py"],teal)
node((1385,890,1815,1035),"Local JSONL records",["orders · complaints","refunds · callbacks"],amber)
node((1990,890,2290,1035),"Meta messaging",["optional owner alerts","best effort"],purple)
arrow([(555,960),(750,960)])
arrow([(1190,960),(1385,960)])
arrow([(1815,960),(1990,960)])
arrow([(1110,635),(1110,755),(970,755),(970,890)],color="#278c81",width=3)
arrow([(1960,635),(1960,755),(2150,755),(2150,890)],color="#bc8b37",width=3)

# Startup/deployment footer
rounded((55,1170,2345,1435),"#eaf0f7","#d4deea",24)
label(85,1200,"STARTUP, DEPLOYMENT & OPERATIONS",bold,navy,"la")
node((115,1250,615,1390),"Startup preload",["persona + knowledge + prompt","Whisper + selected Piper voice"],"#ffffff")
node((755,1250,1255,1390),"Docker Compose",["voice-agent + Caddy","4 vCPU · 4 GB · host network"],"#ffffff")
node((1395,1250,1845,1390),"Model artifacts",["download_models.py","Whisper + Piper"],"#ffffff")
node((1985,1250,2290,1390),"Health + CI",["/health · offline checks","single Uvicorn worker"],"#ffffff")
arrow([(615,1320),(755,1320)])
arrow([(1255,1320),(1395,1320)])
arrow([(1845,1320),(1985,1320)])

im.save("SYSTEM_ARCHITECTURE.png", optimize=True)
