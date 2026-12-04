import time

from django.conf import settings
from django.core.management.base import BaseCommand

from extraction import services
from extraction.models import Document, TrainingJob


class Command(BaseCommand):
    help = "Process queued documents and training jobs."

    def add_arguments(self, parser):
        parser.add_argument("--once", action="store_true", help="drain the queues, wait for jobs, then exit")
        parser.add_argument("--no-training", action="store_true")
        parser.add_argument("--no-documents", action="store_true")

    def handle(self, *args, **opts):
        self._recover()
        running: dict[int, object] = {}
        poll = settings.FORMNET["POLL_SECONDS"]
        max_jobs = settings.FORMNET["MAX_TRAINING_JOBS"]
        self.stdout.write("worker started")
        while True:
            busy = False
            if not opts["no_documents"]:
                doc = services.claim_next_document()
                if doc:
                    busy = True
                    services.process_document(doc)
                    self.stdout.write(f"document {doc.pk}: {Document.objects.get(pk=doc.pk).status}")
            if not opts["no_training"]:
                self._poll_jobs(running)
                if len(running) < max_jobs:
                    job = services.claim_next_job()
                    if job:
                        busy = True
                        try:
                            running[job.pk] = services.start_training_job(job)
                            self.stdout.write(f"training job {job.pk} started (pid {job.pid})")
                        except Exception as e:
                            job.status, job.error = TrainingJob.Status.FAILED, str(e)
                            job.save()
            if opts["once"]:
                queued_docs = not opts["no_documents"] and Document.objects.filter(status=Document.Status.QUEUED).exists()
                queued_jobs = not opts["no_training"] and TrainingJob.objects.filter(status=TrainingJob.Status.QUEUED).exists()
                if not busy and not queued_docs and not queued_jobs:
                    for jid, proc in list(running.items()):
                        proc.wait()
                    self._poll_jobs(running)
                    if not running:
                        break
            if not busy:
                time.sleep(poll)

    def _poll_jobs(self, running):
        for jid, proc in list(running.items()):
            job = TrainingJob.objects.get(pk=jid)
            if job.status == TrainingJob.Status.CANCELLED and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except Exception:
                    proc.kill()
            rc = proc.poll()
            if rc is not None:
                getattr(proc, "_formnet_log", None) and proc._formnet_log.close()
                job = services.finish_training_job(job, rc)
                self.stdout.write(f"training job {jid}: {job.status}")
                del running[jid]

    def _recover(self):
        n = Document.objects.filter(status=Document.Status.PROCESSING).update(status=Document.Status.QUEUED)
        m = TrainingJob.objects.filter(status=TrainingJob.Status.RUNNING).update(
            status=TrainingJob.Status.FAILED, error="interrupted: worker restarted")
        if n or m:
            self.stdout.write(f"recovered {n} documents, marked {m} interrupted jobs as failed")
