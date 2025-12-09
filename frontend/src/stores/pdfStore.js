import { defineStore } from 'pinia'
import { ref, computed } from 'vue'
import { api } from 'boot/axios'

export const usePdfStore = defineStore('pdfStore', () => {
  const uploadedPdfs = ref([])

  const pdfPreviews = computed(() =>
    uploadedPdfs.value
      .filter(file => file.embedded)
      .map(file =>
        `${api.defaults.baseURL}/verification/pdf-preview/${encodeURIComponent(file.name)}`
      )
  )

  function getPdfByName(name) {
    return uploadedPdfs.value.find(f => f.name === name)
  }
  async function fetchUploadedPdfs() {
    try {
      const { data } = await api.get("/verification/status")
      uploadedPdfs.value = data.map(file => ({
        name: file.name,
        embedded: file.embedded,
        progress: file.progress ?? 0,
        status: file.status || (file.entity_progress === 100 ? 'complete' : 'processing')
      }))

    } catch (e) {
      console.error("Failed to load PDF statuses:", e)
    }
  }
  async function deletePdf(filename) {
    try {
      const { data } = await api.delete(`/verification/pdf/${filename}`)
      if (data.status === "deleted") {
        uploadedPdfs.value = uploadedPdfs.value.filter(f => f.name !== filename)
      } else {
        console.error("Fehler beim Löschen:", data.error)
      }
    } catch (err) {
      console.error("Delete failed:", err)
    }
  }

  async function uploadPdf(file) {
    if (!file) return

    const formData = new FormData()
    formData.append("file", file)

    try {
      const { data } = await api.post("/verification/upload", formData)
      if (data.status === "uploaded") {
        await fetchUploadedPdfs()
      } else {
        console.error("Upload error:", data.error)
        throw new Error(data.error || 'Upload fehlgeschlagen.')
      }
    } catch (err) {
      console.error("Upload failed:", err)
      throw err
    }
  }

  return {
    uploadedPdfs,
    pdfPreviews,
    fetchUploadedPdfs,
    deletePdf,
    uploadPdf,
    getPdfByName
  }
})
