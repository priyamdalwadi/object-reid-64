#import "style.typ": *
#show: body => setup("V2   /   WORKING RESULTS","Open-set re-identification at 64 bytes per object","Version 2 | Review brief",body)
#set par(leading:.48em,spacing:.65em)
#set text(size:11pt)
#text(font:"Calibri",weight:700,size:24pt)[Recognition held up. Rejection did not.]
#v(3pt)
#text(fill:teal,font:"Calibri",size:13pt)[Priyam Dalwadi  ·  #link("https://orcid.org/"+orcid)[ORCID #orcid]  ·  #link("https://doi.org/10.5281/zenodo.25695961")[Original preprint]  ·  #link("https://github.com/priyamdalwadi/object-reid-64/tree/main/v2")[Code and data]]
#v(4pt)
#block(width:100%,fill:rgb("#eef6f4"),inset:10pt,stroke:(left:2pt+teal))[
The frozen method recognized *92.64%* of known returns across 120 previously unused ALOI objects. On 20 CLIP-screened look-alike pairs, the wrong record crossed the threshold *115 times in 2,880 trials (3.99%)*. Both panels missed the target of fewer than 1% direct false matches.]
= What happened on the new objects?
The camera enrolled four masked views per identity at 0°, 20°, 50° and 70°. A single image at 160° tested the full 90° gap. Each stored appearance occupied 64 bytes. Both panels used the original cutoff and the same turntable dataset as the earlier RGB evaluation.
#tab((1fr,auto,auto,auto,auto),[60-object panel],[Recognition],[Worst FA],[Pair crossings],[Worst direction],
[A],[91.48%],[0.021%],[16 / 1,440],[9 / 72],
[B],[93.79%],[2.020%],[99 / 1,440],[65 / 72])
#cap[Ordinary galleries have two candidates. FA is the largest unfamiliar acceptance rate across all splits and angles. Pair crossings count a wrong record above or at threshold even if the right one wins.]

Objects 709 and 711 accounted for all 99 crossings in panel B. The correct record still won and cleared the threshold in 135 of their 144 trials. Ranking alone would hide this problem.

= A stricter cutoff helped larger galleries
After seeing the failures, we reduced the allowable calibration error as gallery size grew, using the original 40 calibration objects. These 20-candidate results pool unfamiliar queries at the 90° gap only. The adjustment still needs independent validation.
#tab((1fr,auto,auto,auto,auto),[Panel],[Original R],[Adjusted R],[Original FA],[Adjusted FA],
[A],[91.48%],[89.75%],[2.105%],[0.760%],
[B],[93.74%],[91.84%],[3.033%],[2.427%])
#cap[R is recognition. Each panel includes 86,400 known and 172,800 unfamiliar decisions. Images recur across gallery configurations.]

= How much does the code choice matter?
On the original 60 validation identities, five seeds gave 96.21% recognition for orthogonal signs and 96.24% for independent signs with the same auxiliary cues. The paired 95% bootstrap interval for their difference was −0.27 to +0.17 percentage points. At a diagnostic 0.5% false-acceptance cap, the orthogonal hybrid reached 95.00% versus 88.63% for weighted signs alone. Those cutoffs used evaluation scores and cannot predict deployment performance.

= Reproduction and hardware
A clean code export on the original host reproduced all 3,978 rows, including thresholds. Median batch-one encoding took 18.69 ms on an RTX 2080 Ti. Scoring 20 records took 0.49 ms on a desktop CPU. Shared models and banks are additional. Jetson latency, energy and a second camera remain untested.
#v(2pt)
#cap[Working update to v1   ·   Internal checks with AI assistance   ·   No journal submission]
