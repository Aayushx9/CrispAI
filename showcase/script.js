const $=id=>document.getElementById(id),player=$("player");
document.querySelector(".bars").innerHTML=[...Array(48)].map((_,i)=>`<i style="height:${18+(i*29)%82}%;animation-delay:-${(i%11)/5}s"></i>`).join("");
let noise,kind="noisy";const KINDS={noisy:"Noisy",rnnoise:"RNNoise",gate:"Spectral gate"};
function seg(id,keys,label,pick){keys.forEach(k=>{const b=document.createElement("button");b.type="button";b.textContent=label(k);b.onclick=()=>{[...$(id).children].forEach(c=>c.setAttribute("aria-pressed",c===b));pick(k)};$(id).append(b)})}
function load(keep){const at=keep?player.currentTime:0,playing=keep&&!player.paused;player.src=`assets/${noise}-${kind}.wav`;player.onloadedmetadata=()=>{player.currentTime=at;if(playing)player.play()};$("now").textContent=`Playing: ${KINDS[kind]} version, ${noise} noise.`}
seg("noises",R.examples,k=>k,k=>{noise=k;$("spec").src=`assets/${k}.png`;load(false)});
seg("kinds",Object.keys(KINDS),k=>KINDS[k],k=>{kind=k;if(noise)load(true)});
function chart(m){const max=Math.max(...R.by_noise.map(r=>r[m]));$("chart").innerHTML=R.examples.map(n=>`<div class="row"><b>${n}</b><div>${R.by_noise.filter(r=>r.noise===n).map(r=>`<small>${r.method}: ${r[m].toFixed(m==="si_sdr"?1:3)}${m==="si_sdr"?" dB":""}</small><span style="width:${Math.max(0,r[m]/max*100)}%;background:${r.method[0]==="R"?"var(--b)":r.method[0]==="S"?"var(--a)":"#77829a"}"></span>`).join("")}</div></div>`).join("")}
const M={si_sdr:"SI-SDR",stoi:"STOI",pesq:"PESQ"};seg("metrics",Object.keys(M),k=>M[k],chart);
$("rtf").textContent="Processing time per second of audio on the benchmark machine: "+Object.entries(R.rtf).map(([k,v])=>`${k} ${v} s`).join("; ")+".";
[$("noises").children[R.examples.indexOf("Babble")],$("kinds").children[0],$("metrics").children[0]].forEach(b=>b.click());
