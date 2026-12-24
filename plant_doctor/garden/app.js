"use strict";
const $=id=>document.getElementById(id);

const modelSelect = $("model-select");
const comparison = $("comparison");

function renderComparison(data) {
    const container = $("comparison-cards");
    container.replaceChildren();

    $("agreement").textContent = data.agreement
        ? "All three models agree."
        : "Models disagree. Expert confirmation is recommended.";

    for (const prediction of data.predictions) {
        const card = document.createElement("article");
        card.className = "comparison-card";

        if (prediction.model_id === "abcl_adaptive") {
            card.classList.add("adaptive-card");
        }

        const name = document.createElement("small");
        name.textContent = prediction.model_name;

        const disease = document.createElement("h3");
        disease.textContent = prediction.disease
            .replaceAll("_", " ").replace(/\s+/g, " ").trim();

        const confidence = document.createElement("strong");
        confidence.textContent = prediction.confidence + " confidence";

        const bar = document.createElement("progress");
        bar.max = 100;
        bar.value = prediction.confidence_score * 100;

        card.append(name, disease, confidence, bar);
        container.append(card);
    }

    comparison.hidden = false;
}

modelSelect.addEventListener("change", () => {
    if (!busy) {
        $("result").hidden = true;
        comparison.hidden = true;
    }
});

const input=$("file"), drop=$("drop"), analyze=$("analyze"), panel=$("upload"), preview=$("preview"), img=$("image"), result=$("result"), message=$("message"), status=$("status");
let selected=null, objectURL=null, busy=false;
const root=document.documentElement;
const themeButton=$("theme-toggle");
function applyTheme(theme, persist=false){
 const dark=theme==="dark";
 root.dataset.theme=dark?"dark":"light";
 themeButton.setAttribute("aria-pressed",String(dark));
 themeButton.setAttribute("aria-label",dark?"Switch to light mode":"Switch to dark mode");
 $("theme-icon").textContent=dark?"☀":"☾";
 $("theme-label").textContent=dark?"Light":"Dark";
 document.querySelector('meta[name="theme-color"]').content=dark?"#142019":"#f6f4ec";
 if(persist){try{localStorage.setItem("ardy-theme",root.dataset.theme);}catch{}}
}
applyTheme(root.dataset.theme==="dark"?"dark":"light");
themeButton.addEventListener("click",()=>applyTheme(root.dataset.theme==="dark"?"light":"dark",true));
const reduced=matchMedia("(prefers-reduced-motion: reduce)");
const visual=$("visual");
visual.addEventListener("pointermove",e=>{if(reduced.matches||e.pointerType==="touch")return;const r=visual.getBoundingClientRect();visual.style.setProperty("--wind",((e.clientX-r.left)/r.width-.5)*3+"deg");});
visual.addEventListener("pointerleave",()=>visual.style.setProperty("--wind","0deg"));
function note(text,error=false){message.textContent=text;message.classList.toggle("error",error);}
function setStatus(text,ready=false){status.textContent=text;status.classList.toggle("ready",ready);}
async function health(){try{const r=await fetch("/health",{cache:"no-store",signal:AbortSignal.timeout(5000)});if(r.status===503){setStatus("Awaiting model");return;}if(!r.ok)throw Error();const d=await r.json();setStatus(d.model_loaded?"3 models ready":"Awaiting model",Boolean(d.model_loaded));}catch{setStatus("API unavailable");}}
health();setInterval(health,15000);
function reset(){if(busy)return;if(objectURL)URL.revokeObjectURL(objectURL);objectURL=null;selected=null;input.value="";img.removeAttribute("src");preview.hidden=true;drop.hidden=false;$("filelabel").hidden=true;result.hidden=true;comparison.hidden=true;analyze.textContent="Upload a leaf ↗";note("Or drag and drop a leaf photo here.");}
async function selectFile(file){if(!file||busy)return;if(!["image/jpeg","image/png"].includes(file.type)){note("Please choose a JPEG or PNG image.",true);return;}if(file.size>5*1024*1024){note("Image exceeds the 5 MB limit.",true);return;}
 const url=URL.createObjectURL(file);const check=new Image();check.src=url;try{await check.decode();if(check.naturalWidth*check.naturalHeight>25000000)throw new Error("Image dimensions too large.");}catch(e){URL.revokeObjectURL(url);note(e.message==="Image dimensions too large."?e.message:"Unable to open this image.",true);return;}
 if(busy){URL.revokeObjectURL(url);return;}if(objectURL)URL.revokeObjectURL(objectURL);objectURL=url;selected=file;img.src=url;preview.hidden=false;drop.hidden=true;result.hidden=true;comparison.hidden=true;$("filelabel").textContent=file.name;$("filelabel").hidden=false;analyze.textContent="Analyze leaf ↗";note("Image ready for analysis.");
}
drop.addEventListener("click",()=>input.click());input.addEventListener("change",()=>selectFile(input.files[0]));$("clear").addEventListener("click",reset);
["dragenter","dragover"].forEach(type=>panel.addEventListener(type,e=>{e.preventDefault();if(!busy)panel.classList.add("dragging");}));["dragleave","drop"].forEach(type=>panel.addEventListener(type,e=>{e.preventDefault();panel.classList.remove("dragging");}));panel.addEventListener("drop",e=>selectFile(e.dataTransfer.files[0]));
function renderTreatment(value){const box=$("treatment");box.replaceChildren();if(typeof value==="string")box.textContent=value;else if(value&&typeof value==="object"){for(const [key,val] of Object.entries(value)){const p=document.createElement("p");p.textContent=(Array.isArray(value)?"":key.replaceAll("_"," ")+": ")+(typeof val==="object"?JSON.stringify(val):String(val));box.append(p);}}else box.textContent="Consult an agricultural expert.";}
analyze.addEventListener("click",async()=>{if(busy)return;if(!selected){input.click();return;}busy=true;modelSelect.disabled=true;analyze.disabled=true;$("clear").disabled=true;result.hidden=true;comparison.hidden=true;$("scan").hidden=false;analyze.textContent="Analyzing…";note("Sending the image to the model…");
try{const form=new FormData();form.append("file",selected);
const mode = modelSelect.value;
form.append("model", mode);
const endpoint = mode === "compare" ? "/compare" : "/predict";
const response=await fetch(endpoint,
{method:"POST",body:form,signal:AbortSignal.timeout(60000)});let data;try{data=await response.json();}catch{throw Error("The API returned an invalid response.");}if(response.status===503){setStatus("Awaiting model");throw Error("The trained model is not loaded yet. Your image is ready; try again after a checkpoint is loaded.");}if(!response.ok)throw Error(typeof data.detail==="string"?data.detail:"Analysis failed. Please try again.");
if (mode === "compare") {
    if (!Array.isArray(data.predictions) ||
        data.predictions.length !== 3) {
        throw Error("Incomplete comparison response.");
    }

    renderComparison(data);
    note("Comparison complete.");
    setStatus("3 models ready", true);
    return;
}
if(typeof data.disease!=="string"||typeof data.confidence!=="string")throw Error("The API returned an incomplete prediction.");
 const conf=Number.parseFloat(data.confidence);if(!Number.isFinite(conf)||conf<0||conf>100)throw Error("Invalid confidence returned by the API.");
 $("disease").textContent=data.disease.replaceAll("_"," ").replace(/\s+/g," ").trim();$("confidence").textContent=data.confidence;$("bar").value=conf;$("backbone").textContent=data.model_name||data.backbone||"";renderTreatment(data.treatment);result.hidden=false;note("Analysis complete.");setStatus("Model ready",true);
}catch(e){note(e.name==="TimeoutError"?"The API took too long to respond. Try again.":e instanceof TypeError?"Cannot connect to the API. Make sure the server is running.":e.message,true);}finally{busy=false;modelSelect.disabled=false;analyze.disabled=false;$("clear").disabled=false;$("scan").hidden=true;analyze.textContent="Analyze again ↗";}
});
