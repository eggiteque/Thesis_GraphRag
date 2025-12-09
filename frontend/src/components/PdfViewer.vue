<template>
    <div class="pdf-viewer">
      <canvas ref="canvas"></canvas>
      <div class="controls q-mt-md">
        <q-btn
          dense
          icon="chevron_left"
          @click="prevPage"
          :disable="pageNum <= 1"
        />
        <span class="q-mx-sm">Seite {{ pageNum }} / {{ numPages }}</span>
        <q-btn
          dense
          icon="chevron_right"
          @click="nextPage"
          :disable="pageNum >= numPages"
        />
      </div>
    </div>
  </template>
  
  <script setup>
  import { ref, watch, onMounted } from 'vue'
  import * as pdfjsLib from 'pdfjs-dist/build/pdf'

  pdfjsLib.GlobalWorkerOptions.workerSrc = './node_modules/pdf.worker.min.js'

  
  const props = defineProps({
    src: {
      type: String,
      required: true
    }
  })
  
  const canvas = ref(null)
  const pdfDoc = ref(null)
  const pageNum = ref(1)
  const numPages = ref(0)
  
  const renderPage = async (num) => {
    const page = await pdfDoc.value.getPage(num)
    const viewport = page.getViewport({ scale: 1.5 })
    const context = canvas.value.getContext('2d')
  
    canvas.value.height = viewport.height
    canvas.value.width = viewport.width
  
    await page.render({ canvasContext: context, viewport }).promise
  }
  
  const loadPdf = async () => {
    if (!props.src) return
    const loadingTask = pdfjsLib.getDocument(props.src)
    pdfDoc.value = await loadingTask.promise
    numPages.value = pdfDoc.value.numPages
    pageNum.value = 1
    renderPage(pageNum.value)
  }
  
  watch(() => props.src, loadPdf)
  onMounted(loadPdf)
  
  function nextPage() {
    if (pageNum.value < numPages.value) {
      pageNum.value++
      renderPage(pageNum.value)
    }
  }
  
  function prevPage() {
    if (pageNum.value > 1) {
      pageNum.value--
      renderPage(pageNum.value)
    }
  }
  </script>
  
  <style scoped>
  .pdf-viewer {
    display: flex;
    flex-direction: column;
    align-items: center;
  }
  canvas {
    border: 1px solid #ccc;
    max-width: 100%;
  }
  .controls {
    display: flex;
    align-items: center;
    justify-content: center;
  }
  </style>
  