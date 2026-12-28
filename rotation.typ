#set page(paper:"a4",margin:14mm)
#set text(font:"Calibri",size:12pt,fill:rgb("#142b40"))
#let teal=rgb("#006557")
#let rust=rgb("#9f3413")
#text(10pt,fill:teal,weight:700)[OBJECT MEMORY   /   WEBCAM PILOT] #h(1fr) #text(10pt)[TOP VIEW]
#v(4pt)
#text(23pt,weight:700)[Turn the object, keep the camera fixed]
#v(2pt)
Tape the sheet flat with its bottom edge toward the camera. Mark a front on each object's base. Place its center on the cross and point the front toward each mark.
#v(5mm)
#align(center)[#box(width:178mm,height:178mm)[
#let at(a,r,body)=place(top+left,dx:89mm-r*calc.sin(a*1deg),dy:89mm+r*calc.cos(a*1deg),body)
#place(top+left,dx:14mm,dy:14mm,circle(radius:75mm,stroke:0.6pt+rgb("#80939a")))
#place(top+left,dx:49mm,dy:49mm,circle(radius:40mm,stroke:0.5pt+rgb("#c5d2d5")))
#for a in range(0,360,step:5){
 let big=(0,20,50,70,160).contains(a)
 let r=if big {0mm} else if calc.rem(a,10)==0 {71mm} else {73mm}
 let color=if a==160 {rust} else if big {teal} else {rgb("#9dabb3")}
 let point(r)=(89mm-r*calc.sin(a*1deg),89mm+r*calc.cos(a*1deg))
 place(top+left,line(start:point(r),end:point(75mm),stroke:if big {1.35pt+color} else {0.5pt+color}))
 if big {at(a,83mm,move(dx:-8mm,dy:-4mm,box(width:16mm,height:8mm,align(center+horizon,text(fill:color,weight:700,size:15pt,str(a)+"Â°")))))}
}
#place(top+left,dx:85mm,dy:89mm,line(length:8mm,stroke:1pt))
#place(top+left,dx:89mm,dy:85mm,line(length:8mm,angle:90deg,stroke:1pt))
]]
#align(center)[#text(13pt,weight:700)[CAMERA SIDE]]
#v(3mm)
#text(fill:teal,weight:700)[ENROLL   /   A and B]   Capture 0Â°, 20Â°, 50Â° and 70Â° in order for each object.

#text(fill:rust,weight:700)[TEST   /   A, B and C]   Point the same front to 160Â°. This is 90Â° beyond 70Â°.

#text(size:10pt)[Use a fixed camera facing the side of the object. Keep the paper still for empty and occupied frames. The app relies on your alignment and does not measure the angle.]
