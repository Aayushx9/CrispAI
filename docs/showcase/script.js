const $=id=>document.getElementById(id),el=(t,text)=>{const e=document.createElement(t);e.textContent=text;return e};
R.findings.forEach((f,i)=>{const li=document.createElement("li"),b=el("button",f.evidence);b.type="button";b.onclick=()=>{document.querySelectorAll("#marks button").forEach(x=>x.setAttribute("aria-pressed",x===b));
$("note").replaceChildren(el("h3",f.category),el("p",`Note ${i+1}. Severity ${f.severity}, confidence ${f.confidence}, ${f.basis}.`),el("p",f.why),el("p","Fix: "+f.fix))};li.append(b);$("marks").append(li)});
document.querySelector("#marks button").click();
const E=R.eval;$("lead").textContent=`On ${E.rows} labelled strings, the classifier reached F1 ${E.model.f1} (precision ${E.model.precision}, recall ${E.model.recall}) in page-grouped cross-validation. The rules reached precision ${E.rules.precision} but recall only ${E.rules.recall}. Red bars: classifier. Black bars: rules. Small categories are unreliable.`;
for(const [name,c] of Object.entries(E.by_category)){const row=el("div","");row.className="row";const v=document.createElement("div");
for(const [k,cls] of [["model",""],["rules","r"]]){const s=el("span","");s.className=cls;s.style.width=c[k]*100+"%";v.append(el("div",`${k==="model"?"Classifier":"Rules"} ${Math.round(c[k]*100)}%`),s)}row.append(el("b",`${name} (${c.n})`),v);$("bars").append(row)}
