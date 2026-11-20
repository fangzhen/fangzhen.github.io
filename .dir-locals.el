((org-mode
  .
  ((eval .
         (setq-local
          org-publish-project-alist
          `(
            ("doc" :components ("doc-org" "doc-static"))
            ("doc-org"
             ;; Path to org files.
             :base-directory ,(expand-file-name "org" (project-root (project-current t)))
             :base-extension "org"
             ;; Path to Jekyll Posts
             :publishing-directory ,(project-root (project-current t))
             :recursive t
             :exclude "^resume/"
             :publishing-function org-html-publish-to-html
             :headline-levels 4
             :html-extension "html"
             :body-only t
             )
            ("doc-static"
             :base-directory ,(expand-file-name "org" (project-root (project-current t)))
             :base-extension "css\\|js\\|png\\|jpg\\|gif\\|pdf\\|mp3\\|ogg\\|swf\\|php"
             :publishing-directory ,(project-root (project-current t))
             :recursive t
             :exclude "^resume/"
             :publishing-function org-publish-attachment)
            )
          )))))
