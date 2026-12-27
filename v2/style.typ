#let ink = rgb("#152e42")
#let grey = rgb("#4c6070")
#let teal = rgb("#00695e")
#let rust = rgb("#943e1d")
#let author = "Priyam Dalwadi"
#let orcid = "0009-0007-6385-407X"
#let t1 = "Open-Set Object Re-identification at 64 Bytes per Object"
#let t2 = "When Look-Alikes Pass the Threshold"
#let subtitle1 = "Reference correction and grayscale transfer across a 90° viewpoint gap"
#let subtitle2 = "A fixed-camera study of 64-byte RGB object records"
#let setup(id, short, title, body) = {
  set document(title:title,author:author)
  set page(paper:"a4",margin:(x:23mm,top:24mm,bottom:23mm),
   header:context [#set text(font:"Calibri",size:8.7pt,fill:grey)
   #smallcaps[VISUAL MEMORY   /   #id] #h(1fr) #short
   #v(2pt)#line(length:100%,stroke:0.55pt+rgb("#a8bbc1"))],
   footer:context [#set text(font:"Calibri",size:8.7pt,fill:grey)
   #author  ·  Preprint  ·  #link("https://creativecommons.org/licenses/by/4.0/")[CC BY 4.0] #h(1fr) #counter(page).display("1") / #counter(page).final().first()])
  set text(font:"Cambria",size:11.9pt,fill:ink,lang:"en")
  set par(justify:true,leading:.59em,spacing:.8em)
  set heading(numbering:"1.1")
  show heading: set text(font:"Calibri",fill:ink,weight:700)
  show heading.where(level:1): set text(size:17pt)
  show heading.where(level:2): set text(size:13pt,fill:teal)
  show heading: set block(above:1.15em,below:.65em)
  show link: set text(fill:teal)
  set math.equation(numbering:none)
  body
}
#let intro(title,subtitle,abstract)={
  block[#set par(justify:false); #text(font:"Calibri",weight:700,size:25pt,tracking:-.2pt,title)]
  v(1pt)
  text(font:"Calibri",fill:teal,size:15.5pt,subtitle)
  v(6pt)
  text(size:12pt,weight:700,author)
  if orcid!="" {h(8pt);link("https://orcid.org/"+orcid)[#text(size:10.5pt)[ORCID #orcid]]}
  v(4pt)
  block(width:100%,inset:(left:11pt,right:11pt,y:9pt),stroke:(left:2pt+teal),fill:rgb("#eef6f4"))[
    #set text(size:11.1pt)
    #text(font:"Calibri",weight:700,fill:teal)[ABSTRACT] #h(3pt)#abstract]
}
#let cap(body)=block(above:4pt,below:9pt)[#set par(justify:false,leading:.4em)
 #text(font:"Calibri",size:9.6pt,fill:grey,body)]
#let tab(cols,..items)=block(width:100%,above:7pt,below:3pt)[
  #set text(font:"Calibri",size:10.5pt)
  #set par(justify:false)
  #show table.cell.where(y:0):set text(fill:white,weight:700)
  #table(columns:cols,align:(x,y)=> if x==0 {left} else {right},
    fill:(x,y)=>if y==0 {ink} else if calc.even(y) {rgb("#edf2f4")},
    inset:(x:6pt,y:4.8pt),stroke:none,..items)
]
#let bar(label,a,b)=block(above:3pt,below:3pt)[
 #set text(font:"Calibri",size:9.5pt)
 #grid(columns:(96pt,1fr,44pt),gutter:3pt,align:(left+horizon,left+horizon,right+horizon),
  [#label],
  stack(dir:ttb,spacing:2pt,..((a,teal),(b,rust)).map(((n,c))=>block(width:100%,fill:rgb("#e8edf0"),height:8pt)[#block(width:n*1%,height:8pt,fill:c)])),
  stack(dir:ttb,spacing:0pt,text(fill:teal,str(a)+"%"),text(fill:rust,str(b)+"%")))]
#let refs(entries)={
 set text(size:9.6pt)
 set par(leading:.38em,spacing:.5em,justify:false)
 for (i,item) in entries.enumerate(){
   grid(columns:(20pt,1fr),[#text(fill:grey)[#(i+1).]],link(item.at(0),item.at(1)))
   v(4pt)
 }
}
#let caveat=[OpenAI Codex and AI agents assisted with study design, software, execution, checks and manuscript drafting. The checks use shared feature caches and are internal consistency checks. No external replication or peer review is claimed.]
#let datasets=(
 ("https://www.cs.columbia.edu/CAVE/software/softlib/coil-20.php",[S. A. Nene, S. K. Nayar and H. Murase. Columbia Object Image Library (COIL-20). Columbia University, CUCS-005-96, 1996.]),
 ("https://www.cs.columbia.edu/CAVE/software/softlib/coil-100.php",[S. A. Nene, S. K. Nayar and H. Murase. Columbia Object Image Library (COIL-100). Columbia University, CUCS-006-96, 1996.]),
 ("https://aloi.science.uva.nl/aloi/description.html",[J. M. Geusebroek, G. J. Burghouts and A. W. M. Smeulders. The Amsterdam Library of Object Images. International Journal of Computer Vision 61, 103–112, 2005.]))
#let enc=(
 ("https://arxiv.org/abs/2104.14294",[M. Caron, H. Touvron, I. Misra, H. Jégou, J. Mairal, P. Bojanowski and A. Joulin. Emerging Properties in Self-Supervised Vision Transformers. ICCV, 2021.]),
 ("https://arxiv.org/abs/2502.14786",[M. Tschannen et al. SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features. arXiv:2502.14786, 2025.]))
#let bankref=("https://arxiv.org/abs/2112.12777",[S.-V. Bogolin, I. Croitoru, H. Jin, Y. Liu and S. Albanie. Cross Modal Retrieval With Querybank Normalisation. CVPR, 2022.])
